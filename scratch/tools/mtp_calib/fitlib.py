"""The calibration math: weighted ridge fits, a seeded rank-16 random-feature
projection, logit application and the acceptance/quality verification metrics.

Everything is Python stdlib (array + struct).  The objective for one observed
(sample i, token t) pair is

    target_logp[i][t]  ~=  base_logit[i][t] + bias[t] + B[t] . (A . h_i)

so a token's (bias, B row) is a small ridge regression on the r+1 features
[1, A.h_i].  A is a seeded sparse sign projection (r rows, --nnz nonzeros per
row); --refine-steps optionally gradient-refines its nonzero entries on a
subsample.  The fit never sees unobserved vocabulary rows: the top-K fields of
STRATA_LOGPOS give exactly the tokens that matter for draft acceptance.
"""
from __future__ import annotations

import math
import random
import struct
from array import array

from safetensors_io import f32_to_half, half_to_f32


# ---------------------------------------------------------------- linear algebra
def solve(matrix, rhs):
    """Solve a small dense system by Gaussian elimination with partial pivoting."""
    n = len(rhs)
    if n == 0:
        return []
    if len(matrix) != n or any(len(row) != n for row in matrix):
        raise ValueError("solve: matrix/rhs shape mismatch")
    a = [list(row) + [float(rhs[i])] for i, row in enumerate(matrix)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(a[i][c]))
        if abs(a[p][c]) < 1e-14:
            raise ValueError("solve: singular matrix")
        if p != c:
            a[c], a[p] = a[p], a[c]
        piv = a[c][c]
        for i in range(c + 1, n):
            f = a[i][c] / piv
            if f == 0.0:
                continue
            a[i][c] = 0.0
            row, prow = a[i], a[c]
            for j in range(c + 1, n + 1):
                row[j] -= f * prow[j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = a[i][n] - sum(a[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / a[i][i]
    return x


def hround(x: float) -> float:
    """Round to the fp16 the inference kernel reads, so verification is exact."""
    return half_to_f32(f32_to_half(x))


def dot(a, b) -> float:
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return s


# ------------------------------------------------------------------- preparation
class Prepared:
    __slots__ = ("samples", "token_ids", "tok_index", "base", "resid", "weight", "nobs",
                 "dim", "target_logp")

    def __init__(self, samples, token_ids, base, resid, weight, dim):
        self.samples = samples
        self.token_ids = token_ids
        self.tok_index = {t: i for i, t in enumerate(token_ids)}
        self.base = base
        self.resid = resid
        self.weight = weight
        self.nobs = sum(len(x) for x in base)
        self.dim = dim
        self.target_logp = [[lp for _, lp in s.obs] for s in samples]


def weight_for(rank_pos: int, total: int, mode: str, tau: float) -> float:
    if mode == "flat":
        return 1.0
    if mode == "rank":
        return 1.0 / math.log2(rank_pos + 2.0)
    if mode == "exp":
        return math.exp(-rank_pos / tau) if tau > 0 else (1.0 if rank_pos == 0 else 0.0)
    raise ValueError(f"--weight {mode}: expected flat, rank or exp")


def prepare(samples, head, token_filter=None, weight_mode="flat", tau=2.0,
            scratch: bool = False):
    """Collect observed tokens, compute base head logits and residuals."""
    toks = set()
    for s in samples:
        for t, _ in s.obs:
            if token_filter is not None and t not in token_filter:
                continue
            toks.add(t)
    token_ids = sorted(t for t in toks if t >= 0 and (head is None or head.row(t) is not None))
    index = {t: i for i, t in enumerate(token_ids)}
    dim = len(samples[0].h)
    if head is not None and head.dim != dim:
        raise ValueError(f"head row width {head.dim} != tap hidden width {dim}")
    base, resid, weight, kept = [], [], [], []
    for s in samples:
        b, r, w, o = [], [], [], []
        for j, (t, lp) in enumerate(s.obs):
            if t not in index or not math.isfinite(lp):
                continue
            z = 0.0 if scratch else dot(head.row(t), s.h)
            b.append(z)
            r.append(lp - z)
            w.append(weight_for(j, len(s.obs), weight_mode, tau))
            o.append((t, lp))
        if o:
            base.append(b); resid.append(r); weight.append(w)
            kept.append(s._replace(obs=o))
    if not token_ids or not kept:
        raise ValueError("no usable (hidden state, top-k logit) pairs after head/vocab filtering")
    return Prepared(kept, token_ids, base, resid, weight, dim), len(token_ids)


def subset_prepared(prep: Prepared, indices) -> Prepared:
    """Keep a deterministic subset of samples, preserving token->row mapping."""
    return Prepared([prep.samples[i] for i in indices], prep.token_ids,
                    [prep.base[i] for i in indices], [prep.resid[i] for i in indices],
                    [prep.weight[i] for i in indices], prep.dim)


def head_logits(prep: Prepared, head) -> list[list[float]]:
    """Base logits from the original head (used as the scale-zp baseline)."""
    out = []
    for s in prep.samples:
        out.append([dot(head.row(t), s.h) for t, _ in s.obs])
    return out


# ---------------------------------------------------------------- projection A
def make_projection(rank: int, dim: int, nnz: int, seed: int):
    """Seeded sparse sign projection; returns rank lists of (indices, values)."""
    if nnz < 1 or nnz > dim:
        raise ValueError(f"--nnz {nnz}: expected 1..{dim}")
    rng = random.Random(seed)
    pattern = []
    scale = 1.0 / math.sqrt(nnz)
    for k in range(rank):
        idx = sorted(rng.sample(range(dim), nnz))
        vals = [(1.0 if rng.getrandbits(1) else -1.0) * scale for _ in idx]
        pattern.append((idx, vals))
    return pattern


def dense_A(pattern, rank: int, dim: int) -> array:
    a = array("f", [0.0]) * (rank * dim)
    for k, (idx, vals) in enumerate(pattern):
        for f, v in zip(idx, vals):
            a[k * dim + f] = v
    return a


def pattern_from_A(A, rank: int, dim: int):
    p = []
    for k in range(rank):
        idx, vals = [], []
        for f in range(dim):
            v = A[k * dim + f]
            if v != 0.0:
                idx.append(f); vals.append(v)
        p.append((idx, vals))
    return p


def features(prepared: Prepared, pattern, rank: int):
    out = []
    for s in prepared.samples:
        h = s.h
        f = [0.0] * rank
        for k, (idx, vals) in enumerate(pattern):
            ssum = 0.0
            for j, v in zip(idx, vals):
                ssum += v * h[j]
            f[k] = ssum
        out.append(f)
    return out


# --------------------------------------------------------------------- fit B/bias
def fit_B(prepared: Prepared, feats, rank: int, ridge: float):
    """Per-token ridge regression on [1, f_0..f_{r-1}].  Returns (B, bias)."""
    nfeat = rank + 1
    gram = [None] * len(prepared.token_ids)
    rhs = [None] * len(prepared.token_ids)
    for v in range(len(prepared.token_ids)):
        gram[v] = [[0.0] * nfeat for _ in range(nfeat)]
        rhs[v] = [0.0] * nfeat
    for i in range(len(prepared.samples)):
        f = feats[i]
        g = [1.0] + f
        for j, (t, _) in enumerate(prepared.samples[i].obs):
            v = prepared.tok_index[t]
            w = prepared.weight[i][j]
            r = prepared.resid[i][j]
            G, y = gram[v], rhs[v]
            for a in range(nfeat):
                ga = w * g[a]
                y[a] += ga * r
                row = G[a]
                for b in range(a, nfeat):
                    row[b] += ga * g[b]
    B, bias = [], []
    for v in range(len(prepared.token_ids)):
        G = gram[v]
        for a in range(nfeat):
            G[a][a] += ridge * (0.01 if a == 0 else 1.0)
            for b in range(a):
                G[a][b] = G[b][a]
        beta = solve(G, rhs[v])
        bias.append(beta[0])
        B.append([hround(x) for x in beta[1:]])
    return B, bias


def refine_A(prepared: Prepared, pattern, rank: int, B, bias, lr: float, seed: int,
             max_samples: int):
    """A few gradient steps on A's nonzero entries (subsampled observations)."""
    rng = random.Random(seed ^ 0xA5A5)
    idxs = list(range(len(prepared.samples)))
    if max_samples and max_samples < len(idxs):
        idxs = sorted(rng.sample(idxs, max_samples))
    grad = [[0.0] * len(pattern[k][0]) for k in range(rank)]
    total = 0.0
    for i in idxs:
        s = prepared.samples[i]
        h = s.h
        for j, (t, _) in enumerate(s.obs):
            v = prepared.tok_index[t]
            pred = bias[v] + sum(B[v][k] * sum(val * h[f] for f, val in zip(*pattern[k]))
                                 for k in range(rank))
            e = prepared.resid[i][j] - pred
            total += e * e
            for k in range(rank):
                bv = B[v][k]
                if bv == 0.0:
                    continue
                coef = 2.0 * lr * e * bv
                fi, vi = pattern[k]
                for q, f in enumerate(fi):
                    grad[k][q] += coef * h[f]
    for k in range(rank):
        idx, vals = pattern[k]
        for q in range(len(idx)):
            vals[q] -= grad[k][q]
    return math.sqrt(total / max(1, len(idxs)))


def correction(features_i, Bv, bias_v: float) -> float:
    s = bias_v
    for k, b in enumerate(Bv):
        s += b * features_i[k]
    return s


# ----------------------------------------------------------------- metrics/verify
def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def metrics(prepared: Prepared, logits_list, window: int = 8):
    """Top-1 agreement, top-K recall, observed-softmax NLL, MSE, expected accepts."""
    n = len(prepared.samples)
    hits = recalls = 0
    nll = mse = 0.0
    counted = 0
    for i, s in enumerate(prepared.samples):
        zs = logits_list[i]
        obs = s.obs
        best = max(range(len(obs)), key=lambda j: zs[j])
        if obs[best][0] == s.argmax:
            hits += 1
        K = len(obs)
        order = sorted(range(K), key=lambda j: -zs[j])[:K]
        recalls += len(set(order)) / max(1, K)
        lse = logsumexp(zs)
        tgt = s.target if any(t == s.target for t, _ in obs) else max(obs, key=lambda p: p[1])[0]
        jt = next(j for j, (t, _) in enumerate(obs) if t == tgt)
        nll += lse - zs[jt]
        mse += sum((zs[j] - lp) ** 2 for j, (_, lp) in enumerate(obs))
        counted += 1
    acc = hits / max(1, n)
    expected = W = float(window)
    if acc < 1.0:
        expected = (1.0 - acc ** W) / (1.0 - acc)
    return {
        "samples": n,
        "observations": prepared.nobs,
        "top1_agreement": acc,
        "topk_recall": recalls / max(1, n),
        "nll": nll / max(1, counted),
        "logit_mse": mse / max(1, prepared.nobs),
        "expected_accepted_per_window": expected,
        "window": window,
    }


def adapted_logits(prepared: Prepared, A, B, bias, token_ids, rank: int, dim: int):
    """Recompute corrected logits exactly as the HIP kernel does (fp16 B, fp32 A)."""
    pat = pattern_from_A(A, rank, dim)
    feats = features(prepared, pat, rank)
    out, tidx = [], {t: i for i, t in enumerate(token_ids)}
    for i, s in enumerate(prepared.samples):
        row = []
        for t, _ in s.obs:
            v = tidx[t]
            row.append(prepared.base[i][len(row)] + correction(feats[i], B[v], bias[v]))
        out.append(row)
    return out


# ----------------------------------------------------------------- scale / zp fit
def quantize_head(head, token_ids, group: int):
    """Per-group affine int8 codes of the head rows.  dequant = code*scale - zp."""
    V, d = len(token_ids), head.dim
    codes = bytearray(V * d)
    scale = [0.0] * ((V + group - 1) // group)
    zp = [0.0] * len(scale)
    for g in range(len(scale)):
        group_ids = token_ids[g * group:(g + 1) * group]
        lo, hi = math.inf, -math.inf
        for t in group_ids:
            row = head.row(t)
            if row is None:
                raise ValueError(f"head row {t} missing during quantization")
            lo = min(lo, min(row)); hi = max(hi, max(row))
        if not math.isfinite(lo):
            lo, hi = -1.0, 1.0
        s = max((hi - lo) / 254.0, 1e-8)
        z = round((hi + lo) / (2.0 * s))
        scale[g], zp[g] = s, z * s
        for v, t in enumerate(group_ids):
            row = head.row(t)
            base = (g * group + v) * d
            for f in range(d):
                q = round(row[f] / s) + z
                codes[base + f] = max(-128, min(127, q)) & 0xFF
    return bytes(codes), scale, zp


def qdot(codes, v: int, h, d: int) -> float:
    base = v * d
    s = 0.0
    for f in range(d):
        b = codes[base + f]
        s += (b if b < 128 else b - 256) * h[f]  # int8 two's complement
    return s


def fit_scale_zp(prepared: Prepared, codes, scale, zp, dim: int, group: int, ridge=1e-3):
    """Fit per-group (scale, zp) so that (q.h)*scale - zp*(sum h) matches target logits."""
    G = len(scale)
    M = [[[0.0, 0.0], [0.0, 0.0]] for _ in range(G)]
    rhs = [[0.0, 0.0] for _ in range(G)]
    hsum = [sum(s.h) for s in prepared.samples]
    for i, s in enumerate(prepared.samples):
        for j, (t, _) in enumerate(s.obs):
            v = prepared.tok_index[t]
            g = v // group
            q = qdot(codes, v, s.h, dim)
            u = (q, -hsum[i])
            w = prepared.weight[i][j]
            r = prepared.resid[i][j]  # target - BASE logit; base must be the old head here
            M[g][0][0] += w * u[0] * u[0]; M[g][0][1] += w * u[0] * u[1]
            M[g][1][1] += w * u[1] * u[1]
            rhs[g][0] += w * u[0] * r
            rhs[g][1] += w * u[1] * r
    out_s, out_z = [], []
    for g in range(G):
        m = M[g]
        m[0][0] += ridge; m[1][1] += ridge
        m[0][1] = m[1][0]
        p = solve(m, rhs[g])
        out_s.append(p[0]); out_z.append(p[1])
    # A log-probability target carries a per-row logsumexp offset that a weight
    # scale/zero-point cannot express; a per-token logit bias absorbs it.
    sums = [0.0] * len(prepared.token_ids)
    counts = [0] * len(prepared.token_ids)
    hs = [sum(s.h) for s in prepared.samples]
    for i, s in enumerate(prepared.samples):
        for j, (t, _) in enumerate(s.obs):
            v = prepared.tok_index[t]
            g = v // group
            pred = qdot(codes, v, s.h, dim) * out_s[g] - out_z[g] * hs[i]
            sums[v] += prepared.resid[i][j] - pred
            counts[v] += 1
    bias = [sums[v] / counts[v] if counts[v] else 0.0 for v in range(len(sums))]
    return out_s, out_z, bias


def lowbit_logits(prepared: Prepared, codes, scale, zp, bias, dim: int, group: int):
    out = []
    for s in prepared.samples:
        hs = sum(s.h)
        row = []
        for t, _ in s.obs:
            v = prepared.tok_index[t]
            g = v // group
            row.append(qdot(codes, v, s.h, dim) * scale[g] - zp[g] * hs + bias[v])
        out.append(row)
    return out
