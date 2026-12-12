"""lowbit_core.py — NumPy reference model of eager and LazyLR (lazy commit + low-rank read) decode with low-bit
arithmetic. Golden model for both hardware kernels (hw/lazylr/gen_data.py, hw/eager/eager_golden.py).

One GDN layer, all heads: state S[h][i=v][j=k], S_t = S_{t-1} A_t + beta v k^T, A = alpha (I - beta k k^T), o = S q.

Knobs (identical for every design, so eager and LazyLR are compared at the same arithmetic precision):
  mac    'fp32'  operands FP32, FP32 accumulate
         'int16' every large-product operand in INT16 block floating point (one scale per row), wide accumulate
         'bf16'  every large-product operand rounded to BF16, FP32 accumulate
  state  storage format of the eager state / the LazyLR checkpoint S_c in DDR:
         'fp32' | 'bf16' | 'int12g32' | 'int10g32' | 'int8g32' | 'fp8g32'  (gN: one BF16 scale per N elements)
  LazyLR read='lr': rank-R copy (Q, B) in BF16, rebuilt at every commit by one warm-started subspace step
         qr='cgs2'      classical Gram-Schmidt x2
         qr=(pw, pq)    shifted CholeskyQR with pw passes for W = orth(S^T Q) and pq passes for Q = orth(S W)
                        (pass 1 shifted by 1e-6 max diag(G); Gram and Cholesky FP32-class, products in `mac`)
  erase  True: GDN (Qwen3.5, S k erase term); False: Mamba-2 (d = beta v, i.e. dt x)
  LazyLRv3: per-head LazyLR with the hardware kernel's commit timing: commits staggered over heads (window of head h
         closes after global token T with (T - tau_h) % M == 0) and new factors used only from the next call boundary
         (multiple of call_len); Q_prev of a commit = the BF16 factor copy (as read from DDR).
         LazyLRv3(tau = M-1 for every head, call_len = 1, qprev_bf16 = False) is exactly GDNLayerV2(mode='lazy', read='lr').
Python 3.6+ / NumPy only.
"""
import numpy as np

F = np.float32


# ---------------------------------------------------------------- number formats
def bf16(x):
    u = np.ascontiguousarray(x, F).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return (u.astype(np.uint32) << 16).view(F).reshape(np.shape(x))


def _e4m3(x):
    x = np.asarray(x, np.float64)
    a = np.abs(x)
    e = np.clip(np.floor(np.log2(np.maximum(a, 1e-300))), -6, 8)
    step = 2.0 ** (e - 3)
    return np.sign(x) * np.minimum(np.round(a / step) * step, 448.0)


def fmt(x, f):
    """Round x [..., n] to storage format f (group scales along the last axis)."""
    if f == "fp32":
        return np.asarray(x, F)
    if f == "bf16":
        return bf16(x)
    kind, g = f.split("g")
    g = int(g)
    sh = x.shape
    xg = np.asarray(x, F).reshape(sh[:-1] + (sh[-1] // g, g))
    amax = np.max(np.abs(xg), axis=-1, keepdims=True) + 1e-30
    if kind == "fp8":
        sc = amax / 448.0
        q = _e4m3(xg / sc) * sc
    else:
        qmax = 2.0 ** (int(kind[3:]) - 1) - 1
        sc = amax / qmax
        q = np.clip(np.round(xg / sc), -qmax, qmax) * sc
    return q.reshape(sh).astype(F)


def bfp16(x):
    x = np.asarray(x, F)
    s = np.max(np.abs(x), axis=-1, keepdims=True) / 32767.0 + 1e-30
    return (np.round(x / s) * s).astype(F)


OPS = {"fp32": lambda x: np.asarray(x, F), "bf16": bf16, "int16": bfp16}

# DDR bytes per state element for each storage format (scales included)
BYTES = {"fp32": 4.0, "bf16": 2.0, "int12g32": 1.5 + 2 / 32., "int10g32": 1.25 + 2 / 32., "int8g32": 1.0 + 2 / 32.,
         "fp8g32": 1.0 + 2 / 32.}


# ---------------------------------------------------------------- orthonormalisation
def cgs2(Y):
    H, d, R = Y.shape
    Q = np.zeros_like(Y)
    for c in range(R):
        y = Y[:, :, c].copy()
        for _ in range(2):
            if c:
                p = np.einsum("hip,hi->hp", Q[:, :, :c], y)
                y = y - np.einsum("hip,hp->hi", Q[:, :, :c], p)
        Q[:, :, c] = y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-30)
    return Q.astype(F)


def cholqr(Y, op, passes):
    for p in range(passes):
        Yo = op(Y)
        G = np.einsum("hic,hid->hcd", Yo, Yo).astype(np.float64)
        sh = (1e-6 * np.max(np.diagonal(G, axis1=1, axis2=2), axis=1) + 1e-30)[:, None, None] if p == 0 else 1e-30
        L = np.linalg.cholesky(G + sh * np.eye(G.shape[-1]))
        Y = np.einsum("hic,hdc->hid", Yo, op(np.linalg.inv(L).astype(F))).astype(F)
    return Y


# ---------------------------------------------------------------- one GDN layer
class GDNLayerV2(object):
    """Drop-in for lazylr.GDNLayer in qwen35.py (same constructor shape S0 [H,dv,dk] and step signature)."""

    def __init__(self, S0, mode="eager", read="full", M=8, R=16, state="bf16", mac="fp32", qr="cgs2", erase=True, **_):
        self.erase = erase
        self.mode, self.read, self.M, self.R, self.state, self.qr = mode, read, M, R, state, qr
        self.op = OPS[mac]
        self.S = fmt(np.asarray(S0, F), state)
        self.buf = []
        if mode == "lazy" and read == "lr":
            self.Q = np.linalg.svd(self.S.astype(np.float64))[0][:, :, :R].astype(F)   # one-time host init
            self._factors()

    def _factors(self):
        self.Qb = bf16(self.Q)
        self.B = bf16(np.einsum("hic,hij->hcj", self.op(self.Q), self.op(self.S)))

    def step(self, q, k, v, a, b):
        op = self.op
        q, k, v = op(q), op(k), op(v)
        if self.mode == "eager":
            S = self.S
            if self.erase:
                kv = np.einsum("hij,hj->hi", op(S), k).astype(F)
                d = (b[:, None] * (v - a[:, None] * kv)).astype(F)
            else:
                d = (b[:, None] * v).astype(F)
            Sn = (a[:, None, None] * S + d[:, :, None] * k[:, None, :]).astype(F)
            o = np.einsum("hij,hj->hi", op(Sn), q).astype(F)
            self.S = fmt(Sn, self.state)
            return o
        self.buf.append((k, v, a, b))
        u, r = np.asarray(q, F), np.zeros(v.shape, F)
        for kj, vj, aj, bj in reversed(self.buf):                       # correction unit (small, FP32)
            c = (bj * np.einsum("hj,hj->h", kj, u)).astype(F)
            r = (r + c[:, None] * vj).astype(F)
            u = (aj[:, None] * (u - c[:, None] * kj)).astype(F) if self.erase else (aj[:, None] * u).astype(F)
        if self.read == "full":
            o = (np.einsum("hij,hj->hi", op(self.S), op(u)) + r).astype(F)
        else:
            y = np.einsum("hcj,hj->hc", op(self.B), op(u)).astype(F)
            o = (np.einsum("hic,hc->hi", op(self.Qb), op(y)) + r).astype(F)
        if len(self.buf) == self.M:
            self.commit()
        return o

    def commit(self):
        op = self.op
        S = self.S.copy()
        for kj, vj, aj, bj in self.buf:                                 # exact replay on the checkpoint
            if self.erase:
                kv = np.einsum("hij,hj->hi", op(S), kj).astype(F)
                d = (bj[:, None] * (vj - aj[:, None] * kv)).astype(F)
            else:
                d = (bj[:, None] * vj).astype(F)
            S = (aj[:, None, None] * S + d[:, :, None] * kj[:, None, :]).astype(F)
        self.S = fmt(S, self.state)
        self.buf = []
        if self.read == "lr":
            So = op(self.S)
            if self.qr == "cgs2":
                W = cgs2(np.einsum("hij,hic->hjc", So, op(self.Q)).astype(F))
                self.Q = cgs2(np.einsum("hij,hjc->hic", So, op(W)).astype(F))
            else:
                pw, pq = self.qr
                W = cholqr(np.einsum("hij,hic->hjc", So, op(self.Q)).astype(F), op, pw)
                self.Q = cholqr(np.einsum("hij,hjc->hic", So, op(W)).astype(F), op, pq)
            self._factors()


# ---------------------------------------------------------------- per-token-per-head DDR bytes (d x d state)
def traffic(design, d=128, dv=None):
    """design kwargs -> (read B, write B) per token per head."""
    dv = dv or d
    n = d * dv
    st = BYTES[design.get("state", "bf16")]
    if design.get("mode", "eager") == "eager":
        return n * st, n * st
    M, R = design.get("M", 8), design.get("R", 16)
    if design.get("read", "full") == "full":
        return n * st + n * st / M, n * st / M
    qb = (dv + d) * R * 2.0
    return qb + (n * st + dv * R * 2.0) / M, (n * st + qb) / M        # + Q_prev read at each refresh


# ---------------------------------------------------------------- hardware-kernel commit timing
class LazyLRv3(object):
    """Per-head LazyLR (read='lr') with the timing of the hardware kernel.

    S0 [H, dv, dk]; tau[h] in [0, M): head h's commit window closes after global token T when (T - tau[h]) % M == 0
    (the first window is short: tau[h] + 1 tokens). The commit (replay of the window on S_c + CholeskyQR refresh)
    happens at that token, but its factors are used only from the next call boundary T' = multiple of call_len
    (T' > T); until then the old factors are read and the correction runs over all tokens since the old factors'
    window (up to M + call_len - 1). call_len must be <= M. qprev_bf16: Q_prev of a commit is bf16(Q) (hardware reads
    the BF16 factor slot) instead of the FP32 Q kept by GDNLayerV2. step(T, q, k, v, a, b) with arrays [H, ...]."""

    def __init__(self, S0, M, R, tau, call_len=1, mac="int16", state="bf16", qr=(1, 1), erase=True, qprev_bf16=True):
        assert 1 <= call_len <= M
        S0 = np.asarray(S0, F)
        self.H, self.M, self.cl, self.qb = S0.shape[0], M, call_len, qprev_bf16
        self.tau = [int(t) % M for t in tau]
        self.L = [GDNLayerV2(S0[h:h + 1], mode="lazy", read="lr", M=M, R=R, state=state, mac=mac, qr=qr, erase=erase)
                  for h in range(self.H)]
        if qprev_bf16:
            for l in self.L:
                l.Q = bf16(l.Q)
        self.pend = [None] * self.H          # (Qb, B, n_tokens_committed) waiting for the next call boundary
        self.nwin = [0] * self.H             # tokens in the open window
        self.ncommit = [0] * self.H          # commits applied (factor slot parity in hardware)
        self.mlog = []                       # per step: list of m (correction length) per head

    def step(self, T, q, k, v, a, b):
        o = np.zeros((self.H, v.shape[-1]), F)
        ms = []
        for h in range(self.H):
            l = self.L[h]
            if T % self.cl == 0 and self.pend[h] is not None:
                l.Qb, l.B, n = self.pend[h]
                del l.buf[:n]
                self.pend[h] = None
                self.ncommit[h] += 1
            op = l.op
            qh, kh, vh = op(q[h:h + 1]), op(k[h:h + 1]), op(v[h:h + 1])
            l.buf.append((kh, vh, np.asarray(a[h:h + 1], F), np.asarray(b[h:h + 1], F)))
            self.nwin[h] += 1
            u, r = np.asarray(qh, F), np.zeros(vh.shape, F)
            for kj, vj, aj, bj in reversed(l.buf):
                c = (bj * np.einsum("hj,hj->h", kj, u)).astype(F)
                r = (r + c[:, None] * vj).astype(F)
                u = (aj[:, None] * (u - c[:, None] * kj)).astype(F) if l.erase else (aj[:, None] * u).astype(F)
            y = np.einsum("hcj,hj->hc", op(l.B), op(u)).astype(F)
            o[h] = (np.einsum("hic,hc->hi", op(l.Qb), op(y)) + r).astype(F)[0]
            ms.append(len(l.buf))
            if (T - self.tau[h]) % self.M == 0:
                n = self.nwin[h]
                assert self.pend[h] is None and n == len(l.buf), "window/buffer mismatch (call_len > M?)"
                keep, Qb0, B0 = l.buf, l.Qb, l.B
                l.buf = list(keep[-n:])
                l.commit()                                   # S <- replay(window), Q <- CholQR refresh, Qb/B new
                self.pend[h] = (l.Qb, l.B, n)
                l.Qb, l.B, l.buf = Qb0, B0, keep
                if self.qb:
                    l.Q = bf16(l.Q)
                self.nwin[h] = 0
        self.mlog.append(ms)
        return o

    @property
    def S(self):
        """checkpoint S_c of every head (as in DDR)"""
        return np.concatenate([l.S for l in self.L], axis=0)

    def S_logical(self):
        """state after the last token (FP64): S_c + exact replay of the open window (tokens after the last commit)"""
        out = []
        for h, l in enumerate(self.L):
            S = l.S[0].astype(np.float64)
            for kj, vj, aj, bj in (l.buf[len(l.buf) - self.nwin[h]:] if self.nwin[h] else []):
                k, v, a, b = kj[0].astype(np.float64), vj[0].astype(np.float64), float(aj[0]), float(bj[0])
                d = b * (v - a * S @ k) if l.erase else b * v
                S = a * S + np.outer(d, k)
            out.append(S)
        return np.array(out)
