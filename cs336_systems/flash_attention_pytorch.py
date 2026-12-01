import math

import torch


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
