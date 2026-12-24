"""Smoke test and speed check for flash-linear-attention's gated delta rule on this GPU.

Run inside the fl-env environment, from your Linux home folder:
    python fla_smoke_test.py

1. Correctness: the chunked kernel (used for training) against fla's step-by-step kernel.
2. Write strength beta up to 2, which Fledgling uses (Part I: beta in (0, 2)).
3. Speed: one layer's memory, forward + backward, against causal softmax attention and against the
   dense part of a layer (projections + MLP), at the pilot's batch shape: 8 sequences x 1,024 tokens.
The first run compiles the Triton kernels, which can take a minute or two; later runs start fast.
"""
import torch
import torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

dev = "cuda"
torch.manual_seed(0)


def inputs(B, T, H, K, V, dtype, beta_max=1.0, requires_grad=False):
    """Unit-norm queries and keys (as Fledgling's codes are), a log decay g close to 0, and beta."""
    q = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1).to(dtype)
    v = torch.randn(B, T, H, V, device=dev).to(dtype)
    g = F.logsigmoid(torch.randn(B, T, H, device=dev) + 3.0)          # float32, as fla's own layers pass it
    beta = (beta_max * torch.rand(B, T, H, device=dev)).to(dtype)
    ts = (q, k, v, g, beta)
    return tuple(t.requires_grad_() for t in ts) if requires_grad else ts


# 1. Correctness, in float32 on a short input
q, k, v, g, beta = inputs(2, 256, 4, 64, 64, torch.float32)
o1, s1 = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, output_final_state=True)
o2, s2 = fused_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, output_final_state=True)
print(f"1. chunked vs step-by-step: max |output diff| {(o1 - o2).abs().max().item():.1e}, "
      f"max |state diff| {(s1 - s2).abs().max().item():.1e}   (under ~1e-2 is normal: the chunked kernel uses TF32)")

# 2. beta up to 2
q, k, v, g, beta = inputs(2, 256, 4, 64, 64, torch.float32, beta_max=2.0)
o1, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta)
o2, _ = fused_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta)
print(f"2. beta up to 2: max |output diff| {(o1 - o2).abs().max().item():.1e}, all finite: {torch.isfinite(o1).all().item()}")


# 3. Speed: forward + backward, bfloat16
def time_ms(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


B, T, d = 8, 1024, 768
bf = torch.bfloat16


def attention_step(H=12, D=64):
    q, k, v = (torch.randn(B, H, T, D, device=dev, dtype=bf, requires_grad=True) for _ in range(3))

    def f():
        F.scaled_dot_product_attention(q, k, v, is_causal=True).float().sum().backward()
    return f


def memory_step(H, K, V=64):
    q, k, v, g, beta = inputs(B, T, H, K, V, bf, requires_grad=True)

    def f():
        o, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta)
        o.float().sum().backward()
    return f


def param(*shape):
    return (torch.randn(*shape, device=dev, dtype=bf) * 0.02).requires_grad_()


def dense_step(ffn=4 * d):
    """The part of a layer every model shares: q/k/v and output projections plus the MLP."""
    x = torch.randn(B * T, d, device=dev, dtype=bf, requires_grad=True)
    w_qkv, w_o, w_1, w_2 = param(d, 3 * d), param(d, d), param(d, ffn), param(ffn, d)

    def f():
        a = (x @ w_qkv)[:, :d] @ w_o
        (F.gelu(a @ w_1) @ w_2).float().sum().backward()
    return f


dense = time_ms(dense_step())
attn = time_ms(attention_step())
cases = [("Gated DeltaNet memory: 12 heads, keys 64", memory_step(12, 64)),
         ("Fledgling S + P stacked: 24 heads, keys 128", memory_step(24, 128)),
         ("Sparse P alone: 12 heads, keys 256", memory_step(12, 256))]
print(f"\n3. One layer, forward + backward, {B} x {T} tokens, width {d}")
print(f"   dense part (projections + MLP):          {dense:7.1f} ms")
print(f"   causal attention, 12 heads x 64:          {attn:7.1f} ms   -> transformer layer ~{dense + attn:.1f} ms")
for name, fn in cases:
    m = time_ms(fn)
    print(f"   {name:41s} {m:7.1f} ms   -> layer ~{dense + m:.1f} ms, {(dense + m) / (dense + attn):.2f}x the transformer layer")
print(f"\nPeak GPU memory used: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
