import math

import torch
import triton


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
        # The 0s in that matrix represent positions that are not masked
        mask = torch.triu(torch.ones(n, m, dtype=bool, device=Q.device), 1)
        S = S.masked_fill(mask, NEG)

    P = torch.exp(S - L.unsqueeze(-1))
    dV = P.transpose(-2, -1) @ dO
    dP = dO @ V.transpose(-2, -1)
    dS = P * (dP - D)
    dQ = dS @ K * scale
    dK = dS.transpose(-2, -1) @ Q * scale
    return dQ, dK, dV


class FlashAttentionPytorch(torch.autograd.Function):
    Q_TILE = 16
    K_TILE = 16

    @staticmethod
    def forward(
        ctx, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, is_causal: False
    ) -> torch.Tensor:
        """
        Q, K, V are (..., seq, d). The leading dims may be (batch,),
        (batch, heads), or nothing at all -- `...` indexing handles all three.

        A finite sentinel rather than -inf: masked blocks then give
        exp(NEG - NEG) = exp(0) = 1 instead of exp(-inf + inf) = NaN.
        finfo picks a value that is representable in the tensor's own dtype,
        which a hardcoded -1e30 would not be in fp16.
        """

        # dims
        *_, Nq, D = Q.shape
        Nk = K.shape[-2]
        Bq, Bk = FlashAttentionPytorch.Q_TILE, FlashAttentionPytorch.K_TILE

        scale = 1.0 / math.sqrt(D)
        # sentinel
        NEG = torch.finfo(Q.dtype).min

        O = torch.empty_like(Q)
        L = torch.empty(Q.shape[:-1], device=Q.device, dtype=Q.dtype)

        for i in range(0, Nq, Bq):
            Qi = Q[..., i : i + Bq, :]
            rows = Qi.shape[-2]

            m = torch.full(
                (*Qi.shape[:-1], 1), NEG, device=Q.device, dtype=Q.dtype
            )  # store max across rows
            l = torch.zeros_like(m)
            o = torch.zeros_like(Qi)

            for j in range(0, Nk, Bk):
                Kj, Vj = K[..., j : j + Bk, :], V[..., j : j + Bk, :]
                S = Qi @ Kj.transpose(-2, -1) * scale

                if is_causal:
                    # Global indices, not local: a bare arange(Bk) would be
                    # right for j == 0 and silently wrong everywhere else.
                    qi = torch.arange(i, i + rows, device=Q.device)[:, None]
                    kj = torch.arange(j, j + Kj.shape[-2], device=Q.device)[None, :]
                    S = torch.where(qi >= kj, S, NEG)

                # Apply softmax now
                m_new = torch.maximum(m, S.amax(dim=-1, keepdim=True))
                P = torch.exp(S - m_new)
                alpha = torch.exp(m - m_new)

                l = alpha * l + P.sum(dim=-1, keepdim=True)
                o = alpha * o + P @ Vj
                m = m_new

            O[..., i : i + Bq, :] = o / l
            L[..., i : i + Bq] = (m + torch.log(l)).squeeze(
                -1
            )  # squeeze removes last (extra) dim 1

        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        ctx.scale = scale
        return O

    @staticmethod
    def backward(ctx, dO):
        L, Q, K, V, O = ctx.saved_tensors
        dQ, dK, dV = flash_backward(Q, K, V, O, dO, L, ctx.is_causal)
        return dQ, dK, dV, None


# -----------FlashAttention-2 Benchmarking
print(
    f"{'d_model':>8}{'seq':>7}{'fwd ms':>10}{'bwd ms':>10}"
    f"{'mem GB fwd':>12}{'predicted':>11}{'mem GB bwd':>12}"
)


# forward
def fwd_callable(d_model: int, seq: int, device: torch.device, dtype: torch.dtype):

    gen = torch.Generator(device=device).manual_seed(1)

    def rand():
        return torch.randn(
            seq,
            d_model,
            device=device,
            dtype=dtype,
            generator=gen,
            requires_grad=True,
        )

    q, k, v = rand(), rand(), rand()

    # model
    attention = FlashAttentionPytorch.apply(q, k, v, True)
    attention.sum()


# backward
def fwd(d_model: int, seq: int, device: torch.device, dtype: torch.dtype):

    gen = torch.Generator(device=device).manual_seed(1)

    def rand():
        return torch.randn(
            seq,
            d_model,
            device=device,
            dtype=dtype,
            generator=gen,
            requires_grad=True,
        )

    q, k, v = rand(), rand(), rand()

    # model
    attention = FlashAttentionPytorch.apply(q, k, v, True)
    loss = attention.sum()
    return loss


def bwd_callable(loss: torch.Tensor):
    loss.backward()


D_MODELS = [16, 32, 64, 128]
SEQ_LENS = [256, 1024, 4096, 8192, 16384]


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--dtype", default="fp32")
    p.add_argument("--d-models", type=int, nargs="+", default=D_MODELS)
    p.add_argument("--seq-lengths", type=int, nargs="+", default=SEQ_LENS)
    p.add_argument("warmup-time", type=int, default=1000)
    p.add_argument("run-time", type=int, default=1000)
    args = p.parse_args(argv)

    device = "cuda"
    if args.dtype == "fp16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
    print(f"{'d_model':>8}{'seq':>7}{'dtype':>10}{'fwd ms':>10}{'bwd ms':>10}")

    import itertools

    for d_model, seq in itertools.product(args.d_models, args.seq_lens):
        try:
            fwd = triton.testing.do_bench(
                lambda: fwd_callable(d_model, seq, device, dtype),
                warmup=args.warmup_time,
                runs=args.run_time,
            )

            loss = fwd(d_model, seq, device, dtype)
            bwd = triton.testing.do_bench(
                lambda: bwd_callable(loss), warmup=args.warmup_time, runs=args.run_time
            )
        except torch.OutOfMemoryError:
            print(f"{d_model:>8}{seq:>7}{dtype:>10}{'OOM':>10}{'':>10}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        print(f"{d_model:>8}{seq:>7}{dtype:>10}{fwd.mean:>10.2f}{bwd.mean:>10.2f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
