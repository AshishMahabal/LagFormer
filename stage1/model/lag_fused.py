from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["lag_pair_stats", "HAS_TRITON"]
HAS_TRITON = True


@triton.jit
def _lag_fwd_kernel(I, Z, Q, V, ZA_, QA_, CORR, CNT, DISP,
                    A, K, C,
                    s_ib, s_ik, s_zb, s_qb, s_zab, s_qab,
                    s_cb, s_ca, s_ck, s_nb, s_na,
                    ABLK: tl.constexpr, BK: tl.constexpr, BA: tl.constexpr,
                    CP: tl.constexpr):
    b = tl.program_id(0)
    kb = tl.program_id(1)
    ab = tl.program_id(2)
    ks = kb * BK + tl.arange(0, BK)
    cs = tl.arange(0, CP)
    kmask = ks < K
    cmask = cs < C
    acc = tl.zeros([BK, CP], dtype=Z.dtype.element_ty)
    accn = tl.zeros([BK], dtype=Z.dtype.element_ty)
    accd = tl.zeros([BK], dtype=Z.dtype.element_ty)
    Ib = I + b * s_ib
    Zb = Z + b * s_zb
    Qb = Q + b * s_qb
    Vb = V + b * s_qb
    for a_off in range(0, ABLK, BA):
        as_ = ab * ABLK + a_off + tl.arange(0, BA)
        amask = as_ < A
        m2 = kmask[:, None] & amask[None, :]
        ip = Ib + ks[:, None] * s_ik + as_[None, :]
        ilo = tl.load(ip, mask=m2, other=0)
        ihi = tl.load(ip + s_ik, mask=m2, other=0)
        m3 = m2[:, :, None] & cmask[None, None, :]
        zlo = tl.load(Zb + ilo[:, :, None] * C + cs[None, None, :], mask=m3, other=0.0)
        zhi = tl.load(Zb + ihi[:, :, None] * C + cs[None, None, :], mask=m3, other=0.0)
        za = tl.load(ZA_ + b * s_zab + as_[:, None] * C + cs[None, :],
                     mask=amask[:, None] & cmask[None, :], other=0.0)
        acc += tl.sum((zhi - zlo) * za[None, :, :], axis=1)
        vlo = tl.load(Vb + ilo, mask=m2, other=0.0)
        vhi = tl.load(Vb + ihi, mask=m2, other=0.0)
        qlo = tl.load(Qb + ilo, mask=m2, other=0.0)
        qhi = tl.load(Qb + ihi, mask=m2, other=0.0)
        qa = tl.load(QA_ + b * s_qab + as_, mask=amask, other=0.0)
        dn = vhi - vlo
        accn += tl.sum(dn, axis=1)
        accd += tl.sum(dn * qa[None, :] + (qhi - qlo), axis=1)
    tl.store(CORR + b * s_cb + ab * s_ca + ks[:, None] * s_ck + cs[None, :], acc,
             mask=kmask[:, None] & cmask[None, :])
    tl.store(CNT + b * s_nb + ab * s_na + ks, accn, mask=kmask)
    tl.store(DISP + b * s_nb + ab * s_na + ks, accd, mask=kmask)


@triton.jit
def _lag_bwd_anchor_kernel(I, Z, V, GC, GD, DZA, DQA,
                           A, K, C,
                           s_ib, s_ik, s_zb, s_qb, s_gcb, s_gck, s_gdb,
                           s_dzb, s_dqb,
                           BK: tl.constexpr, BA: tl.constexpr, CP: tl.constexpr):
    b = tl.program_id(0)
    ab = tl.program_id(1)
    as_ = ab * BA + tl.arange(0, BA)
    cs = tl.arange(0, CP)
    amask = as_ < A
    cmask = cs < C
    acc = tl.zeros([BA, CP], dtype=Z.dtype.element_ty)
    accq = tl.zeros([BA], dtype=Z.dtype.element_ty)
    Ib = I + b * s_ib
    Zb = Z + b * s_zb
    Vb = V + b * s_qb
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        kmask = ks < K
        m2 = kmask[:, None] & amask[None, :]
        ip = Ib + ks[:, None] * s_ik + as_[None, :]
        ilo = tl.load(ip, mask=m2, other=0)
        ihi = tl.load(ip + s_ik, mask=m2, other=0)
        m3 = m2[:, :, None] & cmask[None, None, :]
        zlo = tl.load(Zb + ilo[:, :, None] * C + cs[None, None, :], mask=m3, other=0.0)
        zhi = tl.load(Zb + ihi[:, :, None] * C + cs[None, None, :], mask=m3, other=0.0)
        gc = tl.load(GC + b * s_gcb + ks[:, None] * s_gck + cs[None, :],
                     mask=kmask[:, None] & cmask[None, :], other=0.0)
        acc += tl.sum((zhi - zlo) * gc[:, None, :], axis=0)
        vlo = tl.load(Vb + ilo, mask=m2, other=0.0)
        vhi = tl.load(Vb + ihi, mask=m2, other=0.0)
        gd = tl.load(GD + b * s_gdb + ks, mask=kmask, other=0.0)
        accq += tl.sum((vhi - vlo) * gd[:, None], axis=0)
    tl.store(DZA + b * s_dzb + as_[:, None] * C + cs[None, :], acc,
             mask=amask[:, None] & cmask[None, :])
    tl.store(DQA + b * s_dqb + as_, accq, mask=amask)


@triton.jit
def _lag_bwd_cumsum_kernel(J, ZA, HZ, HQ, DZ, DQ,
                           L, K1, C,
                           s_jb, s_jk, s_zab, s_hzb, s_hzk, s_hqb, s_dzb, s_dqb,
                           BK: tl.constexpr, BP: tl.constexpr, CP: tl.constexpr):
    b = tl.program_id(0)
    pb = tl.program_id(1)
    ps = pb * BP + tl.arange(0, BP)
    cs = tl.arange(0, CP)
    pmask = ps < L
    cmask = cs < C
    acc = tl.zeros([BP, CP], dtype=ZA.dtype.element_ty)
    accq = tl.zeros([BP], dtype=ZA.dtype.element_ty)
    Jb = J + b * s_jb
    ZAb = ZA + b * s_zab
    for k0 in range(0, K1, BK):
        ks = k0 + tl.arange(0, BK)
        kmask = ks < K1
        m2 = kmask[:, None] & pmask[None, :]
        j = tl.load(Jb + ks[:, None] * s_jk + ps[None, :], mask=m2, other=0)
        m3 = m2[:, :, None] & cmask[None, None, :]
        zag = tl.load(ZAb + j[:, :, None] * C + cs[None, None, :], mask=m3, other=0.0)
        hz = tl.load(HZ + b * s_hzb + ks[:, None] * s_hzk + cs[None, :],
                     mask=kmask[:, None] & cmask[None, :], other=0.0)
        acc -= tl.sum(zag * hz[:, None, :], axis=0)
        hq = tl.load(HQ + b * s_hqb + ks, mask=kmask, other=0.0)
        accq -= tl.sum(j.to(ZA.dtype.element_ty) * hq[:, None], axis=0)
    tl.store(DZ + b * s_dzb + ps[:, None] * C + cs[None, :], acc,
             mask=pmask[:, None] & cmask[None, :])
    tl.store(DQ + b * s_dqb + ps, accq, mask=pmask)


_FWD = dict(ABLK=128, BK=16, BA=8, CP=32, num_warps=4)
_BWD_A = dict(BK=16, BA=8, CP=32, num_warps=4)
_BWD_C = dict(BK=16, BP=8, CP=32, num_warps=4)


def _prefix(x):
    zero = x.new_zeros((x.shape[0], 1) + tuple(x.shape[2:]))
    return torch.cat([zero, x.cumsum(1)], dim=1).contiguous()


class _LagPairStats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, q, v, t_s, edges):
        B, L, C = z.shape
        K1 = edges.numel()
        K = K1 - 1
        z = z.contiguous(); q = q.contiguous(); v = v.contiguous()
        nv = v.sum(1)
        A = max(int(nv.max().item()), 1)
        ta = t_s[:, :A]
        bt = (ta.unsqueeze(1) + edges.view(1, -1, 1)).reshape(B, K1 * A)
        I = torch.searchsorted(t_s, bt).to(torch.int32).view(B, K1, A)
        del bt
        Z, Q, V = _prefix(z), _prefix(q), _prefix(v)
        cfg = _FWD
        n_ab = triton.cdiv(A, cfg["ABLK"])
        corr_p = z.new_empty(B, n_ab, K, C)
        cnt_p = z.new_empty(B, n_ab, K)
        disp_p = z.new_empty(B, n_ab, K)
        grid = (B, triton.cdiv(K, cfg["BK"]), n_ab)
        _lag_fwd_kernel[grid](
            I, Z, Q, V, z, q, corr_p, cnt_p, disp_p, A, K, C,
            I.stride(0), I.stride(1), Z.stride(0), Q.stride(0), z.stride(0), q.stride(0),
            corr_p.stride(0), corr_p.stride(1), corr_p.stride(2),
            cnt_p.stride(0), cnt_p.stride(1),
            ABLK=cfg["ABLK"], BK=cfg["BK"], BA=cfg["BA"], CP=cfg["CP"],
            num_warps=cfg["num_warps"])
        corr = corr_p.sum(1)
        cnt = cnt_p.sum(1)
        disp = disp_p.sum(1) - 2.0 * corr.sum(-1)
        ctx.save_for_backward(z, Z, V, I, nv)
        ctx.A, ctx.K, ctx.C, ctx.L = A, K, C, L
        return corr, disp, cnt

    @staticmethod
    def backward(ctx, gc, gd, gn):
        z, Z, V, I, nv = ctx.saved_tensors
        A, K, C, L = ctx.A, ctx.K, ctx.C, ctx.L
        B = z.shape[0]
        K1 = K + 1
        gc = gc.contiguous().to(z.dtype)
        gd = gd.contiguous().to(z.dtype)
        gcp = gc - 2.0 * gd.unsqueeze(-1)
        dza = z.new_empty(B, A, C)
        dqa = z.new_empty(B, A)
        cfg = _BWD_A
        grid = (B, triton.cdiv(A, cfg["BA"]))
        _lag_bwd_anchor_kernel[grid](
            I, Z, V, gcp, gd, dza, dqa, A, K, C,
            I.stride(0), I.stride(1), Z.stride(0), V.stride(0),
            gcp.stride(0), gcp.stride(1), gd.stride(0), dza.stride(0), dqa.stride(0),
            BK=cfg["BK"], BA=cfg["BA"], CP=cfg["CP"], num_warps=cfg["num_warps"])
        pad_c = gcp.new_zeros(B, 1, C)
        g_ext = torch.cat([pad_c, gcp, pad_c], dim=1)
        hz = (g_ext[:, :-1] - g_ext[:, 1:]).contiguous()
        pad_1 = gd.new_zeros(B, 1)
        d_ext = torch.cat([pad_1, gd, pad_1], dim=1)
        hq = (d_ext[:, :-1] - d_ext[:, 1:]).contiguous()
        pq = torch.arange(L, device=z.device, dtype=torch.int32).view(1, 1, L).expand(B, K1, L).contiguous()
        J = torch.searchsorted(I, pq, right=True).to(torch.int32)
        del pq
        ZA = _prefix(z[:, :A])
        dzc = z.new_empty(B, L, C)
        dqc = z.new_empty(B, L)
        cfg = _BWD_C
        grid = (B, triton.cdiv(L, cfg["BP"]))
        _lag_bwd_cumsum_kernel[grid](
            J, ZA, hz, hq, dzc, dqc, L, K1, C,
            J.stride(0), J.stride(1), ZA.stride(0), hz.stride(0), hz.stride(1),
            hq.stride(0), dzc.stride(0), dqc.stride(0),
            BK=cfg["BK"], BP=cfg["BP"], CP=cfg["CP"], num_warps=cfg["num_warps"])
        nvl = nv.long()
        za_tot = ZA[torch.arange(B, device=z.device), nvl]
        dz = dzc + (za_tot * hz.sum(1)).unsqueeze(1)
        dq = dqc + (nv * hq.sum(1)).unsqueeze(1)
        dz[:, :A] += dza
        dq[:, :A] += dqa
        return dz, dq, None, None, None


def lag_pair_stats(z, q, v, t_s, edges):
    return _LagPairStats.apply(z, q, v, t_s, edges)
