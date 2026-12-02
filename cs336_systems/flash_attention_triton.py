import math

import torch
import triton
import triton.language as tl


@torch.compile
def flash_backward(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    O: torch.Tensor,
    dO: torch.Tensor,
    L: torch.Tensor,
    is_causal,
):
    D = (O * dO).sum(dim=-1, keepdim=True)
    scale = 1.0 / math.sqrt(Q.shape[-1])
    # not sure whether I should do tiling here or they are not asking for it
    S = Q @ K.transpose(-2, -1) * scale
    if is_causal:
        NEG = torch.finfo(Q.dtype).min
        n, m = Q.shape[-2], K.shape[-2]
        mask = torch.triu(torch.ones(n, m, dtype=bool, device=Q.device), 1)
        S = S.masked_fill(mask, NEG)
    P = torch.exp(S - L.unsqueeze(-1))
    dV = P.transpose(-2, -1) @ dO
    dP = dO @ V.transpose(-2, -1)
    dS = P * (dP - D)
    dQ = dS @ K * scale
    dK = dS.transpose(-2, -1) @ Q * scale
    return dQ, dK, dV


@triton.jit
def flash_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    L_ptr,
    stride_qb,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vk,
    stride_vd,
    stride_ob,
    stride_oq,
    stride_od,
    stride_lb,
    stride_lq,
    N_QUERIES,
    N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    # program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    # Block pointers
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    NEG = -1e6
    # initialize a buffers to write to
    o = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m = tl.full((Q_TILE_SIZE,), NEG, dtype=tl.float32)

    Qi = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    for j in range(0, N_KEYS, K_TILE_SIZE):
        Kj = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        Vj = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
        S = tl.dot(Qi, tl.trans(Kj)) * scale

        # if causal, apply mask
        if is_causal:
            q_start = query_tile_index * Q_TILE_SIZE
            qi = q_start + tl.arange(0, Q_TILE_SIZE)[:, None]
            kj = j + tl.arange(0, K_TILE_SIZE)[None, :]
            S = tl.where(qi >= kj, S, NEG)

        # Apply softmax now
        m_new = tl.maximum(m, tl.max(S, axis=1))
        P = tl.exp(S - m_new[:, None])
        alpha = tl.exp(m - m_new)

        l = alpha * l + tl.sum(P, axis=1)
        o = alpha[:, None] * o + tl.dot(P.to(Vj.dtype), Vj)
        m = m_new
        # advance the pointers
        K_block_ptr = tl.core.advance(K_block_ptr, (K_TILE_SIZE, 0))
        V_block_ptr = tl.core.advance(V_block_ptr, (K_TILE_SIZE, 0))

    tl.store(
        O_block_ptr,
        (o / l[:, None]).to(Qi.dtype),
        boundary_check=(0, 1),
    )
    tl.store(L_block_ptr, m + tl.log(l), boundary_check=(0,))

    # Now use the earlier triton kernel to write a fused torch.autograd.Function


import torch


class FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, is_causal: False
    ):
        (qb, qq, qd) = Q.shape
        (_, kk, kd) = K.shape
        (_, _, vd) = V.shape

        assert qd == kd == vd, "d_model of Query, Key, and Value do not match."
        assert Q.is_cuda and K.is_cuda and V.is_cuda, "Expected CUDA tensors"
        assert Q.is_contiguous() and K.is_contiguous() and V.is_contiguous(), (
            "Expected contiguous tensors"
        )
        assert qq >= 16, "Atleast 16 queries required"
        assert kk >= 16, "Atleast 16 keys required"

        ctx.is_causal = is_causal
        ctx.N_KEYS = kk
        ctx.N_QUERIES = qq
        ctx.Q_TILE_SIZE = 16
        ctx.K_TILE_SIZE = 16
        ctx.D = qd
        ctx.scale = 1.0 / (qd**0.5)

        # empty result tensors
        O = torch.empty((qb, qq, vd), device=Q.device, dtype=Q.dtype)
        L = torch.empty((qb, qq), device=Q.device, dtype=torch.float32)
        flash_fwd_kernel[(triton.cdiv(qq, 16), qb)](
            Q,
            K,
            V,
            O,
            L,
            Q.stride(0),
            Q.stride(1),
            Q.stride(2),
            K.stride(0),
            K.stride(1),
            K.stride(2),
            V.stride(0),
            V.stride(1),
            V.stride(2),
            O.stride(0),
            O.stride(1),
            O.stride(2),
            L.stride(0),
            L.stride(1),
            qq,
            kk,
            ctx.scale,
            qd,
            ctx.Q_TILE_SIZE,
            ctx.K_TILE_SIZE,
            is_causal,
        )

        ctx.save_for_backward(Q, K, V, O, L)

        return O

    @staticmethod
    def backward(ctx, dO):
        Q, K, V, O, L = ctx.saved_tensors
        dQ, dK, dV = flash_backward(Q, K, V, O, dO, L, ctx.is_causal)
        return dQ, dK, dV, None


# -----------FlashAttention-2 Benchmarking---------------#
# make inputs
def make_inputs(d_model: int, seq: int, device: torch.device, dtype: torch.dtype):

    gen = torch.Generator(device=device).manual_seed(1)

    def rand():
        return torch.randn(
            1,
            seq,
            d_model,
            device=device,
            dtype=dtype,
            generator=gen,
            requires_grad=True,
        )

    q, k, v = rand(), rand(), rand()
    return q, k, v


# forward
def fwd_callable(q, k, v):
    # model
    attention = FlashAttention.apply(q, k, v, True)
    attention.sum()


# backward
def bwd_callable(q, k, v):
    attention = FlashAttention.apply(q, k, v, True)
    loss = attention.sum()
    loss.backward()


D_MODELS = [16, 32, 64, 128]
SEQ_LENS = [256, 1024, 4096, 8192, 16384]


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--dtype", default="fp32")
    p.add_argument("--d-models", type=int, nargs="+", default=D_MODELS)
    p.add_argument("--seq-lens", type=int, nargs="+", default=SEQ_LENS)
    p.add_argument("--warmup-time", type=int, default=1000)
    p.add_argument("--run-time", type=int, default=1000)
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dtype == "fp16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
    print(f"{'d_model':>8}{'seq':>7}{'dtype':>10}{'fwd ms':>10}{'bwd ms':>10}")

    import itertools

    for d_model, seq in itertools.product(args.d_models, args.seq_lens):
        q, k, v = make_inputs(d_model, seq, device, dtype)
        try:
            fwd_ms = triton.testing.do_bench(
                lambda: fwd_callable(q, k, v),
                warmup=args.warmup_time,
                rep=args.run_time,
                return_mode="mean",
            )
            bwd_ms = triton.testing.do_bench(
                lambda: bwd_callable(q, k, v),
                warmup=args.warmup_time,
                rep=args.run_time,
                return_mode="mean",
                grad_to_none=[q, k, v],
            )
        except torch.OutOfMemoryError:
            print(f"{d_model:>8}{seq:>7}{dtype!s:>10}{'OOM':>10}{'':>10}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        print(f"{d_model:>8}{seq:>7}{dtype!s:>10}{fwd_ms:>10.2f}{bwd_ms:>10.2f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
