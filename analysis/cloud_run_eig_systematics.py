"""Systematic errors of the eigenstate instrument fit (exploratory, chosen after the data).

The fit of analysis/cloud_run_eig_instrument.py bounds the one-step terms m0 and m1 of the E0 and E0R
records with statistical errors only. A review of 24 December 2026 found that its conventions move m0 and
m1 by about 1e-4 and that some quantities derived from it were wrong. This script measures those effects.
Everything here was chosen after the data and after that review. instrument_reading.json, whose method was
committed before it was applied, stays unchanged and supplies the central values.

Model. The same block model (32 patterns of x, F1, F2, R, P; populations of |0>, |1> and leaked levels) with
these options:

  transition convention  "d": every level change between two reports sits in d_s (published fit).
                         "pre": decay before the pulse (c1), decay during the readout (d1), failed flips (gF)
                         and spurious flips at R (gR). "pre, excitation": excitation before the pulse (c0)
                         in place of gR.
  leak return            fixed at 0.015 per step (published) or free per qubit
  leak classes           one, or two with their own probability of being read as "1"
  decay spread           a two-point mixture of shots or stretches with decay rates (1 +- h)
  mask                   prev_next (the published numbers of the paper), prev, or "joint": the prev blocks with
                         the result of the next block's check (normal, leaked, other) as part of the pattern

The joint fit uses the next check as data in place of selecting on it, so a leak that starts inside the block
is identified by what follows it.

Parts of the saved JSON:
  t1               decay per period and T1, corrected and superseded formula, against calibration
  systematics      every variant's m0, m1 and deviance, the shifts, and the limits under the rules of RULES
  null_bias        the same fits applied to exact pattern frequencies of a memoryless chain with each
                   record's own rates: the bias of each variant when there is no memory
  coverage         multinomial replicas of memoryless chains: coverage of the quoted intervals and rate of
                   3-sigma flags at the fitted rates, and with e1 or e0 at or near zero
  misread_of_one   shares of the misread of a fresh |1> that stay in |1>, decayed, or are a failed flip
  heralding        what the AH and AS jobs show about the first readout
  assignment       AS rates per qubit with their in-chain counterparts

Usage (NumPy, SciPy through the instrument script; no contact with any provider):
  python3 analysis/cloud_run_eig_systematics.py selftest
  python3 analysis/cloud_run_eig_systematics.py run --output analysis/cloud_run_eig_systematics.json
Run without -I, as for the instrument script. Exits nonzero if a self-test fails. "run" includes the self-tests.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cloud_run_eig_instrument as inst  # noqa: E402
import cloud_run_eigenstate as eig  # noqa: E402
import cloud_run_followup as followup  # noqa: E402

DATA = os.path.join(os.path.dirname(HERE), "data", "cloudrun")
RUNS = {"E0": "2026-11-19_eig", "E0R": "2026-11-19_eigrepeat"}
HERALD = "2026-11-19_herald"
CONTROLS = (124, 144, 6, 59)                  # qubits with a large equator covariance
SEED = 20261224
REPLICAS, JK_REPLICAS = 1000, 100
WORKERS = 3                                   # processes; every task has its own seed, so the result does not depend on it
RULES = {
    "final": "|published value| + 3 x (published standard error) x sqrt(deviance / dof of the published fit, at least 1) "
             "+ the largest shift of any variant on either mask or in the joint fit, added linearly",
    "next_check_only": "the same with the shifts of the prev_next and joint variants only",
    "envelope": "largest over all variants of |variant value|, + 3 x the same scaled standard error",
    "published": "|published value| + 3 x published standard error (statistical only)"}

# ---------------------------------------------------------------- batched model
# name, scale, lower, upper; the first 18 are those of the instrument script
PARAMS = list(inst.PARAMS) + [
    ("gF", 1e-3, 0.0, 0.05), ("gR", 1e-3, 0.0, 0.05),                          # failed flip, spurious flip at R
    ("ret", 1e-2, 0.0, 0.6), ("retB", 1e-2, 0.0, 0.8),                         # leak return per step, class A and B
    ("fB", 0.1, 0.0, 1.0), ("qB", 0.2, 0.0, 1.0),                              # share of class B, its "1" probability
    ("h", 0.3, 0.0, 0.95), ("y0", 1e-3, -0.02, 0.05), ("y1", 1e-3, -0.02, 0.05),  # decay spread, extra misread at F1
    ("cL", 1e-3, 0.0, 0.2), ("cO", 1e-2, 0.0, 0.3),                            # next check leaked / other, unleaked end
    ("aL", 0.5, 0.0, 1.0), ("aO", 0.2, 0.0, 1.0), ("bL", 0.5, 0.0, 1.0), ("bO", 0.2, 0.0, 1.0)]
NAMES = [p[0] for p in PARAMS]
IX = {n: i for i, n in enumerate(NAMES)}
SCALE, LOW, HIGH = (np.array([p[k] for p in PARAMS], float) for k in (1, 2, 3))
DEFAULT = np.array([{**inst.START, "c0": 0.0, "c1": 0.0, "gF": 0.0, "gR": 0.0, "ret": inst.G_DN, "retB": -1.0, "fB": 0.0,
                     "qB": 0.5, "h": 0.0, "y0": 0.0, "y1": 0.0, "cL": 1e-3, "cO": 0.03, "aL": 0.6, "aO": 0.2, "bL": 0.3,
                     "bO": 0.3}[n] for n in NAMES], float)     # retB < 0: class B returns like class A
KINDS = {"prev_next": 1, "prev": 0, "joint": 2}


def _end_levels(t: np.ndarray, spread: float | np.ndarray = 1.0) -> np.ndarray:
    """(batch, 32, 4) joint probability of the pattern and the final level (0, 1, leaked A, leaked B)."""
    n = t.shape[0]
    v = {k: t[:, i] for k, i in IX.items()}
    c1, d1, d1r = v["c1"] * spread, v["d1"] * spread, v["d1r"] * spread
    q = np.stack([v["q2"], v["qB"]], 1)
    f = np.stack([1 - v["fB"], v["fB"]], 1)
    a = np.zeros((n, 2, 4))
    nl = 1 - v["lam"]
    a[:, 0, 0], a[:, 1, 0] = nl * (1 - v["p1"]) * (1 - v["a0"]), nl * (1 - v["p1"]) * v["a0"]
    a[:, 1, 1], a[:, 0, 1] = nl * v["p1"] * (1 - v["a1"]), nl * v["p1"] * v["a1"]
    a[:, 1, 2:], a[:, 0, 2:] = v["lam"][:, None] * f * q, v["lam"][:, None] * f * (1 - q)
    c = np.zeros((n, 4, 4))
    c[:, 0, 0], c[:, 0, 1], c[:, 1, 0], c[:, 1, 1] = 1 - v["c0"], v["c0"], c1, 1 - c1
    for j, g in ((2, v["ret"]), (3, np.where(v["retB"] < 0, v["ret"], v["retB"]))):
        c[:, j, 1], c[:, j, j] = g, 1 - g
    before, readout = {}, {}
    for step in ("flip", "id"):
        pf = 1 - v["gF"] if step == "flip" else v["gR"]
        pulse = np.zeros((n, 4, 4))
        pulse[:, 0, 0] = pulse[:, 1, 1] = 1 - pf
        pulse[:, 0, 1] = pulse[:, 1, 0] = pf
        pulse[:, 2, 2] = pulse[:, 3, 3] = 1
        before[step] = c @ pulse
        m = np.zeros((n, 2, 2, 4, 4))                                  # [previous report, report, in, out]
        for s in (0, 1):
            g, d = v[f"g{s}"], ((v["d0"], d1) if step == "flip" else (v["d0r"], d1r))[s]
            for rp in (0, 1):
                e = np.maximum(v[f"e{s}"] + (v[f"m{s}"] if rp else 0.0), 0.0)
                m[:, rp, 1, s, 2:], m[:, rp, 0, s, 2:] = g[:, None] * f * q, g[:, None] * f * (1 - q)
                m[:, rp, s, s, s], m[:, rp, 1 - s, s, s] = (1 - g) * (1 - e - d), (1 - g) * e
                m[:, rp, 1 - s, s, 1 - s] = (1 - g) * d
        for j in (0, 1):
            m[:, :, 1, 2 + j, 2 + j], m[:, :, 0, 2 + j, 2 + j] = q[:, j, None], 1 - q[:, j, None]
        readout[step] = m
    first = readout["flip"].copy()                                     # F1 with its own extra misread
    for s in (0, 1):
        y = ((1 - v[f"g{s}"]) * v[f"y{s}"])[:, None]
        first[:, :, 1 - s, s, s] += y
        first[:, :, s, s, s] -= y
    for k, step in enumerate(inst.STEPS):
        b = a @ before[step]
        m = first if k == 0 else readout[step]
        a = np.empty((n, 2 * b.shape[1], 4))
        for rp in (0, 1):
            for rep in (0, 1):
                a[:, 2 * rp + rep::4] = b[:, rp::2] @ m[:, rp, rep]
    return a


def probs(t: np.ndarray, kind: str) -> np.ndarray:
    """Pattern probabilities: (batch, 32), or (batch, 96) = 32 patterns x next check (normal, leaked, other) if joint."""
    h = t[:, IX["h"]]
    a = _end_levels(t) if not np.any(h) else 0.5 * (_end_levels(t, 1 + h) + _end_levels(t, 1 - h))
    if kind == "joint":
        w = np.zeros((len(t), 4, 3))
        for lev, (l, o) in enumerate((("cL", "cO"), ("cL", "cO"), ("aL", "aO"), ("bL", "bO"))):
            leaked, other = t[:, IX[l]], t[:, IX[o]]
            w[:, lev] = np.stack([(1 - leaked) * (1 - other), leaked, (1 - leaked) * other], 1)
        return (a @ w).reshape(len(t), 96)
    w = np.ones((len(t), 4))
    if kind == "prev_next":
        w[:, 2:] = t[:, IX["rho"], None]
    p = np.einsum("bkl,bl->bk", a, w)
    return p / p.sum(1, keepdims=True)


def deviance(c: np.ndarray, p: np.ndarray) -> np.ndarray:
    mu = c.sum(1, keepdims=True) * p
    return 2.0 * np.sum(np.where(c > 0, c * np.log(np.where(c > 0, c, 1.0) / mu), 0.0), axis=1)


def _tie(t: np.ndarray, conv: str) -> np.ndarray:
    if conv == "d":
        return t
    t = t.copy()
    t[:, IX["d1r"]] = t[:, IX["d1"]]               # "pre": decay during a readout does not depend on the step
    return t


def _p(t: np.ndarray, kind: str, conv: str) -> np.ndarray:
    return np.maximum(probs(_tie(t, conv), kind), 1e-300)


def jacobian(t: np.ndarray, free: np.ndarray, kind: str, conv: str) -> np.ndarray:
    """d p / d(parameter / scale), central differences: (batch, cells, free)."""
    n, f, h = len(t), len(free), 1e-4
    big = np.repeat(t[:, None], 2 * f, axis=1)
    j = np.arange(f)
    big[:, j, free] += h * SCALE[free]
    big[:, f + j, free] -= h * SCALE[free]
    p = probs(_tie(big.reshape(2 * n * f, -1), conv), kind).reshape(n, 2 * f, -1)
    return ((p[:, :f] - p[:, f:]) / (2 * h)).transpose(0, 2, 1)


def fit(c: np.ndarray, free: list, start: np.ndarray, kind: str, conv: str, iters: int = 400) -> tuple:
    """Bounded maximum-likelihood fits of many count tables at once (Fisher scoring with damping).

    Returns the parameters (batch, all) and the deviances."""
    c = np.atleast_2d(np.asarray(c, float))
    n, idx = len(c), np.array([IX[k] for k in free])
    sc, lo, hi, eye = SCALE[idx], LOW[idx], HIGH[idx], np.eye(len(idx))
    t = np.broadcast_to(start, (n, len(NAMES))).copy()
    t[:, idx] = np.clip(t[:, idx], lo, hi)
    dev, damp = deviance(c, _p(t, kind, conv)), np.full(n, 1e-3)
    active, calm = np.ones(n, bool), np.zeros(n, int)
    for _ in range(iters):
        i = np.flatnonzero(active)
        if not i.size:
            break
        ti, tot = t[i], c[i].sum(1, keepdims=True)
        p, jac = _p(ti, kind, conv), jacobian(ti, idx, kind, conv)
        grad = np.einsum("bkf,bk->bf", jac, c[i] / p - tot)
        info = np.einsum("bkf,bk,bkg->bfg", jac, tot / p, jac)
        u = ti[:, idx]
        held = ((u <= lo + 1e-12) & (grad < 0)) | ((u >= hi - 1e-12) & (grad > 0))
        grad = np.where(held, 0.0, grad)
        info = info * (~held)[:, :, None] * (~held)[:, None, :] + held[:, :, None] * eye
        diag = np.einsum("bff->bf", info)
        diag = np.maximum(diag, 1e-6 * diag.max(1, keepdims=True))
        todo, moved = np.arange(i.size), np.zeros(i.size, bool)
        for _ in range(8):
            k = i[todo]
            step = np.linalg.solve(info[todo] + (diag[todo] * damp[k, None])[:, :, None] * eye, grad[todo][..., None])[..., 0] * sc
            new = ti[todo].copy()
            new[:, idx] = np.clip(new[:, idx] + step, lo, hi)
            dnew = deviance(c[k], _p(new, kind, conv))
            ok = dnew <= dev[k]
            g = k[ok]
            gain = dev[g] - dnew[ok]
            t[g], dev[g], damp[g] = new[ok], dnew[ok], np.maximum(damp[g] * 0.1, 1e-12)
            calm[g] = np.where(gain < 1e-6, calm[g] + 1, 0)
            moved[todo[ok]] = True
            todo = todo[~ok]
            if not todo.size:
                break
            damp[i[todo]] *= 10.0
        active[i[~moved]] = False
        active[calm >= 3] = False
    return _tie(t, conv), dev


def fit_best(c: np.ndarray, free: list, starts: list, kind: str, conv: str) -> tuple:
    t, dev = fit(c, free, starts[0], kind, conv)
    for s in starts[1:]:
        t2, dev2 = fit(c, free, s, kind, conv)
        better = dev2 < dev - 1e-3
        t[better], dev[better] = t2[better], dev2[better]
    return t, dev


def fisher_se(t: np.ndarray, free: list, n: np.ndarray, kind: str, conv: str) -> np.ndarray:
    """(batch, all) Fisher errors; parameters at a bound are held there, as in the instrument script."""
    idx = np.array([IX[k] for k in free])
    jac, p = jacobian(t, idx, kind, conv), _p(t, kind, conv)
    info = np.einsum("bkf,bk,bkg->bfg", jac, np.asarray(n, float)[:, None] / p, jac)
    u = t[:, idx]
    held = (u <= LOW[idx] + 1e-7) | (u >= HIGH[idx] - 1e-7)
    info = info * (~held)[:, :, None] * (~held)[:, None, :]
    cov = np.linalg.pinv(info, rcond=1e-14, hermitian=True)
    out = np.full((len(t), len(NAMES)), np.nan)
    out[:, idx] = np.where(held, np.nan, np.sqrt(np.clip(np.einsum("bff->bf", cov), 0, None)) * SCALE[idx])
    return out


def col(t: np.ndarray, name: str) -> np.ndarray:
    return t[:, IX[name]]


def put(t: np.ndarray, **kw) -> np.ndarray:
    t = np.atleast_2d(t).copy()
    for k, v in kw.items():
        t[:, IX[k]] = v
    return t


# ---------------------------------------------------------------- variants

COMMON = ["p1", "a0", "a1", "lam", "q2", "g0", "g1", "e0", "e1"]
FREE_D = COMMON + ["d0", "d1", "d0r", "d1r", "m0", "m1"]
FREE_PRE = COMMON + ["c1", "d1", "gF", "gR", "m0", "m1"]
FREE_EXC = COMMON + ["c1", "d1", "gF", "c0", "m0", "m1"]
NEXT_1, NEXT_2 = ["cL", "cO", "aL", "aO"], ["bL", "bO", "fB", "qB"]


def _null(free: list) -> list:
    return [k for k in free if k not in ("m0", "m1")]


def split_transitions(t: np.ndarray, excitation: bool = False) -> np.ndarray:
    """Starting point of the "pre" convention from a fit in the "d" convention (first order, no excitation)."""
    d0, d1, d0r, d1r = (col(t, k) for k in ("d0", "d1", "d0r", "d1r"))
    gf = np.clip((d0 + d1 - d1r + (0 if excitation else d0r)) / 2, 1e-5, None)
    early = np.maximum(d1 - gf, 1e-5)
    return put(t, gF=gf, c1=np.maximum(d0 - gf, 1e-5), d1=early, d1r=early, d0=0.0, d0r=0.0,
               **{"c0" if excitation else "gR": d0r})


def mask_variants(c: np.ndarray, kind: str) -> dict:
    """All fits of one mask, name -> (parameters, deviances, free names, convention)."""
    rho = ["rho"] if kind == "prev_next" else []
    s0 = put(DEFAULT, rho=0.2 if rho else 1.0)[0]
    out = {}

    def add(name, free, starts, conv):
        t, dev = fit_best(c, free + rho, starts, kind, conv)
        out[name] = (t, dev, free + rho, conv)
        return t

    t0, _ = fit(c, _null(FREE_D) + rho, s0, kind, "d")
    base = add("published form", FREE_D, [t0, s0], "d")
    pre = add("pre", FREE_PRE, [split_transitions(base)], "pre")
    add("pre, excitation", FREE_EXC, [split_transitions(base, True)], "pre")
    for lab, free, s, conv in (("published form", FREE_D, base, "d"), ("pre", FREE_PRE, pre, "pre")):
        r = add(f"{lab}, free return", free + ["ret"], [s, put(s, ret=0.06), put(s, ret=0.15)], conv)
        two = add(f"{lab}, two classes", free + ["fB", "qB"],
                  [put(s, fB=f, qB=q, g1=1.2 * col(s, "g1")) for f in (0.1, 0.4) for q in (0.1, 0.6)], conv)
        both = add(f"{lab}, two classes, free return", free + ["fB", "qB", "ret"],
                   [two, put(two, ret=0.06), put(r, fB=0.2, qB=0.3)], conv)
    add("pre, decay spread", FREE_PRE + ["h"], [put(pre, h=0.2), put(pre, h=0.5)], "pre")
    add("pre, two classes, free return, decay spread", FREE_PRE + ["fB", "qB", "ret", "h"],
        [put(both, h=0.2), put(both, h=0.5)], "pre")
    return out


def joint_variants(c96: np.ndarray, memory: bool = True) -> dict:
    """Fits of the prev blocks with the next check's result in the pattern."""
    pick = (lambda f: f) if memory else _null
    c32 = c96.reshape(len(c96), 32, 3).sum(2)
    t, _ = fit(c32, _null(FREE_D), put(DEFAULT, rho=1.0)[0], "prev", "d")
    s = split_transitions(t)
    out = {}

    def add(name, free, starts):
        f = pick(free)
        t, dev = fit_best(c96, f, starts, "joint", "pre")
        out[name] = (t, dev, f, "pre")
        return t

    one = add("one class", FREE_PRE + NEXT_1 + ["ret"], [put(s, ret=g) for g in (0.015, 0.08, 0.2)])
    two = add("two classes, common return", FREE_PRE + NEXT_1 + NEXT_2 + ["ret"],
              [put(one, fB=f, qB=q) for f in (0.1, 0.4) for q in (0.2, 0.7)])
    own = add("two classes, own returns", FREE_PRE + NEXT_1 + NEXT_2 + ["ret", "retB"],
              [put(two, retB=g) for g in (0.03, 0.15, 0.4)] + [put(one, fB=0.3, qB=q, retB=g) for q in (0.4, 0.9) for g in (0.02, 0.4)])
    if memory:
        add("two classes, own returns, separate F1 misread", FREE_PRE + NEXT_1 + NEXT_2 + ["ret", "retB", "y0", "y1"], [own])
    add("two classes, own returns, decay spread", FREE_PRE + NEXT_1 + NEXT_2 + ["ret", "retB", "h"],
        [put(own, h=0.2), put(own, h=0.5)])
    return out


# ---------------------------------------------------------------- records

def group_counts(run: str) -> np.ndarray:
    """(qubits, groups, 32, 4): prev blocks by pattern and next check (normal, leaked, other, no next block)."""
    with np.load(os.path.join(DATA, RUNS[run], "E0.npz")) as z:
        r = z["r"]
    sets, shots, nq, k = r.shape
    nb = k // eig.BLOCK
    weight = np.array([16, 8, 4, 2, 1])
    out = np.zeros((nq, inst.GROUPS, 32, 4), np.int64)
    for g, ids in enumerate(np.array_split(np.arange(sets), inst.GROUPS)):
        for q in range(nq):
            x = r[ids[0]:ids[-1] + 1, :, q]
            check = followup.check_states(x, eig.BLOCK)
            pat = (x.reshape(-1, shots, nb, eig.BLOCK)[:, :, 1:, list(inst.POS)] == -1) @ weight
            nxt = np.full_like(check, 3)
            nxt[..., :-1] = check[..., 1:]
            keep = check[..., :-1] == 0
            out[q, g] = np.bincount((4 * pat + nxt[..., 1:])[keep], minlength=128).reshape(32, 4)
    return out


def load(run: str, name: str) -> dict:
    with open(os.path.join(DATA, RUNS.get(run, run), name), encoding="utf-8") as fh:
        return json.load(fh)


def e5(x) -> float:
    """A probability in units of 1e-5, one decimal."""
    return round(float(x) * 1e5, 1)


def pt(x) -> float:
    """A probability in percentage points, three decimals."""
    return round(float(x) * 100, 3)


def systematics(counts: dict, readings: dict, layout: list) -> tuple:
    """Variants, shifts and limits per run and qubit. Returns the JSON block and the fits (for later parts)."""
    keys = [(run, q) for run in RUNS for q in range(len(layout))]
    tot = np.stack([counts[run][q].sum(0) for run, q in keys]).astype(float)       # (16, 32, 4)
    fits = {"prev_next": mask_variants(tot[:, :, 0], "prev_next"), "prev": mask_variants(tot.sum(2), "prev"),
            "joint": joint_variants(tot[:, :, :3].reshape(-1, 96))}
    size = {"prev_next": tot[:, :, 0].sum(1), "prev": tot.sum((1, 2)), "joint": tot[:, :, :3].sum((1, 2))}
    se = {k: {n: fisher_se(v[0], v[2], size[k], k, v[3]) for n, v in f.items()} for k, f in fits.items()}
    # jackknife errors of the best joint fit over the same 16 groups of sets
    ref = "two classes, own returns"
    t, _, free, conv = fits["joint"][ref]
    grp = np.stack([counts[run][q] for run, q in keys]).astype(float)[..., :3]
    left = (grp.sum(1, keepdims=True) - grp).reshape(-1, 96)
    tj, _ = fit(left, free, np.repeat(t, inst.GROUPS, axis=0), "joint", conv)
    tj = tj.reshape(len(keys), inst.GROUPS, -1)
    jk = np.sqrt((inst.GROUPS - 1) / inst.GROUPS * np.sum((tj - tj.mean(1, keepdims=True)) ** 2, axis=1))
    out: dict = {"units": "1e-5", "published_mask": "prev_next", "rules": RULES, "runs": {}}
    for i, (run, q) in enumerate(keys):
        pub = readings[run]["qubits"][str(layout[q])]["prev_next"]
        wm = pub["with_memory"]
        scale = math.sqrt(max(1.0, wm["deviance"] / wm["dof"]))
        row: dict = {"published": {"m0": [e5(pub["m0"]["value"]), e5(pub["m0"]["se"])],
                                   "m1": [e5(pub["m1"]["value"]), e5(pub["m1"]["se"])],
                                   "deviance": wm["deviance"], "dof": wm["dof"], "error_scale": round(scale, 2)}, "variants": {}}
        for k, f in fits.items():
            cells = 95 if k == "joint" else 31
            row["variants"][k] = {n: {"m0": [e5(col(v[0], "m0")[i]), e5(col(se[k][n], "m0")[i])],
                                      "m1": [e5(col(v[0], "m1")[i]), e5(col(se[k][n], "m1")[i])],
                                      "deviance": round(float(v[1][i]), 1), "dof": cells - len(v[2]),
                                      "return_per_step": round(float(col(v[0], "ret")[i]), 3)} for n, v in f.items()}
        jdev, jdof = fits["joint"][ref][1][i], 95 - len(free)
        jscale = math.sqrt(max(1.0, jdev / jdof))
        row["limits"] = {}
        row["joint_fit"] = {"fit": ref, "error_scale": round(jscale, 2)}
        for nm in ("m0", "m1"):
            v0, s0 = pub[nm]["value"], pub[nm]["se"]
            val = {(k, n): float(col(v[0], nm)[i]) for k, f in fits.items() for n, v in f.items()}
            shift = {kv: x - v0 for kv, x in val.items()}
            big = max(shift, key=lambda kv: abs(shift[kv]))
            near = max((kv for kv in shift if kv[0] != "prev"), key=lambda kv: abs(shift[kv]))
            scaled = 3 * s0 * scale
            row["limits"][nm] = {
                "z_scaled": round(v0 / (s0 * scale), 1), "statistical_scaled_x3": e5(scaled), "largest_shift": [e5(shift[big]), f"{big[0]}: {big[1]}"],
                "largest_shift_next_check": [e5(shift[near]), f"{near[0]}: {near[1]}"],
                "final": e5(abs(v0) + scaled + abs(shift[big])),
                "next_check_only": e5(abs(v0) + scaled + abs(shift[near])),
                "envelope": e5(max(abs(x) for x in val.values()) + scaled), "published": e5(abs(v0) + 3 * s0),
                "convention_shift": e5(val["prev_next", "pre"] - val["prev_next", "published form"]),
                "optimizer_shift": e5(shift["prev_next", "published form"]),
                "largest_value_prev_next": e5(max((val[kv] for kv in val if kv[0] == "prev_next"), key=abs)),
                "largest_value_any": e5(max(val.values(), key=abs))}
            js = max(float(col(se["joint"][ref], nm)[i]), float(col(jk, nm)[i]))
            jv = val["joint", ref]
            row["joint_fit"][nm] = {"value": e5(jv), "se": e5(js), "z_scaled": round(jv / (js * jscale), 1),
                                    "limit_scaled": e5(abs(jv) + 3 * js * jscale)}
        out["runs"].setdefault(run, {})[str(layout[q])] = row
    summary: dict = {}
    for nm in ("m0", "m1"):
        for rule in RULES:
            v = {(run, q): out["runs"][run][q]["limits"][nm][rule] for run in RUNS for q in out["runs"][run]}
            top = max(v, key=lambda k: v[k])
            rest = max((k for k in v if k[1] != top[1]), key=lambda k: v[k])
            summary.setdefault(rule, {})[nm] = {"largest": v[top], "qubit": top[1], "run": top[0],
                                                "largest_on_other_qubits": v[rest], "other_qubit": rest[1], "other_run": rest[0]}
        for lab in ("largest_value_prev_next", "largest_value_any"):
            v = {(run, q): out["runs"][run][q]["limits"][nm][lab] for run in RUNS for q in out["runs"][run]}
            top = max(v, key=lambda k: abs(v[k]))
            summary.setdefault(lab, {})[nm] = {"value": v[top], "qubit": top[1], "run": top[0]}
    # both runs combined with the misfit-scaled errors, published values and joint fit
    comb: dict = {}
    for q in out["runs"]["E0"]:
        for nm in ("m0", "m1"):
            for lab in ("published", "joint_fit"):
                rows = [out["runs"][run][q] for run in RUNS]
                x = [(r[lab][nm][0], r[lab][nm][1] * r[lab]["error_scale"]) if lab == "published" else
                     (r[lab][nm]["value"], r[lab][nm]["se"] * r[lab]["error_scale"]) for r in rows]
                w = [1 / e ** 2 for _, e in x]
                mean, err = sum(a * b for (a, _), b in zip(x, w)) / sum(w), 1 / math.sqrt(sum(w))
                comb.setdefault(q, {}).setdefault(nm, {})[lab] = {"value": round(mean, 1), "scaled_se": round(err, 1), "z": round(mean / err, 1)}
    out["both_runs_combined"] = comb
    out["summary"] = summary
    # repeat bias m0 - m1 against twice the equator covariance of the same shots
    carry = {}
    for i, (run, q) in enumerate(keys):
        if layout[q] in CONTROLS:
            pub = readings[run]["qubits"][str(layout[q])]["prev_next"]
            d = load(run, "report.json")["conditions"]["E0"]["per_qubit"][q]["clean"]["B_lag1"][0]
            v0 = pub["m0"]["value"] - pub["m1"]["value"]
            alls = {k: [float(col(v[0], "m0")[i] - col(v[0], "m1")[i]) for v in f.values()] for k, f in fits.items()}
            sc = out["runs"][run][str(layout[q])]["published"]["error_scale"]
            stat = 3 * sc * math.hypot(pub["m0"]["se"], pub["m1"]["se"])
            lim = abs(v0) + stat + max(abs(x - v0) for a in alls.values() for x in a)
            near = abs(v0) + stat + max(abs(x - v0) for k in ("prev_next", "joint") for x in alls[k])
            carry.setdefault(run, {})[str(layout[q])] = {
                "two_D": e5(2 * d), "m0_minus_m1": e5(v0), "joint": e5(alls["joint"][2]), "limit_final": e5(lim),
                "limit_next_check_only": e5(near), "limit_final_over_2D": round(lim / abs(2 * d), 3),
                "limit_next_check_over_2D": round(near / abs(2 * d), 3)}
    out["carry_over"] = carry
    return out, fits, tot


# ---------------------------------------------------------------- bias and coverage without memory

def null_truths(tot: np.ndarray) -> dict:
    """Memoryless joint fits of every record, used as the truth of the null studies."""
    j = joint_variants(tot[:, :, :3].reshape(-1, 96), memory=False)
    return {"two leak classes": j["two classes, own returns"], "two leak classes, decay spread": j["two classes, own returns, decay spread"]}


def _variants_task(task: tuple) -> dict:
    return mask_variants(*task)


def null_bias(tot: np.ndarray, truths: dict, keys: list) -> dict:
    """Fits to the exact pattern frequencies of the memoryless truths, scaled to the record's size (no noise)."""
    out: dict = {"units": "1e-5", "note": "Value of m0 and m1 that each fit returns when the truth is zero, and the deviance "
                                         "the misfit alone produces. Truths are the memoryless joint fits of each record."}
    tasks = []
    for name, (t, *_) in truths.items():
        p = probs(t, "joint").reshape(-1, 32, 3)
        for kind, cells, n in (("prev_next", p[:, :, 0], tot[:, :, 0].sum(1)), ("prev", p.sum(2), tot.sum((1, 2)))):
            tasks.append((cells / cells.sum(1, keepdims=True) * n[:, None], kind))
    done = iter(_parallel(_variants_task, tasks))
    for name, (_, dev, free, _) in truths.items():
        block: dict = {}
        for kind in ("prev_next", "prev"):
            f = next(done)
            for i, (run, q) in enumerate(keys):
                block.setdefault(run, {}).setdefault(q, {"truth_deviance": [round(float(dev[i]), 1), 95 - len(free)]})[kind] = {
                    v: {"m0": e5(col(x[0], "m0")[i]), "m1": e5(col(x[0], "m1")[i]), "deviance": round(float(x[1][i]), 1)}
                    for v, x in f.items()}
        out[name] = block
    return out


def _coverage_row(m_hat, se, dev, dof, truth) -> dict:
    ok = np.isfinite(se) & (se > 0)
    z = (m_hat[ok] - truth) / se[ok]
    lim = np.abs(m_hat[ok]) + 3 * se[ok] * np.sqrt(np.maximum(1.0, dev[ok] / dof))
    return {"true": e5(truth), "mean": e5(m_hat.mean()), "bias": e5(m_hat.mean() - truth), "scatter": e5(m_hat.std(ddof=1)),
            "mean_se": e5(se[ok].mean()) if ok.any() else None, "undefined_se": int((~ok).sum()),
            "within_1se": round(float(np.mean(np.abs(z) <= 1)), 3), "within_3se": round(float(np.mean(np.abs(z) <= 3)), 4),
            "flag_rate_3se": round(float(np.mean(np.abs(m_hat[ok] / se[ok]) > 3)), 4),
            "scaled_limit_covers": round(float(np.mean(lim >= abs(truth))), 4)}


def _published_fit(c: np.ndarray, kind: str, start: np.ndarray | None = None) -> tuple:
    rho = ["rho"] if kind == "prev_next" else []
    if start is None:
        start, _ = fit(c, _null(FREE_D) + rho, put(DEFAULT, rho=0.2 if rho else 1.0)[0], kind, "d")
    t, dev = fit(c, FREE_D + rho, start, kind, "d")
    return t, dev, FREE_D + rho


def _parallel(function, tasks: list) -> list:
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        return pool.map(function, tasks, chunksize=1)


def _own_model_task(task: tuple) -> dict:
    """Replicas drawn from the published model on prev_next at one parameter point."""
    seed, theta, n = task
    p = probs(theta[None], "prev_next")[0]
    c = np.random.default_rng([SEED, 1, seed]).multinomial(int(n), p / p.sum(), size=REPLICAS)
    t, dev, free = _published_fit(c, "prev_next", theta)
    se = fisher_se(t, free, np.full(REPLICAS, n), "prev_next", "d")
    return {nm: _coverage_row(col(t, nm), col(se, nm), dev, 31 - len(free), float(theta[IX[nm]])) for nm in ("m0", "m1")}


def _two_class_task(task: tuple) -> dict:
    """Replicas drawn from a memoryless joint fit (patterns x next check), read on both masks by the published fit."""
    seed, p, n = task
    g = np.random.default_rng([SEED, 2, seed]).multinomial(int(n) // inst.GROUPS, p, size=(REPLICAS, inst.GROUPS))
    g = g.reshape(REPLICAS, inst.GROUPS, 32, 4)
    z, zj, row = {}, {}, {}
    for kind in ("prev_next", "prev"):
        gk = (g[..., 0] if kind == "prev_next" else g.sum(-1)).astype(float)
        c = gk.sum(1)
        th, dev, free = _published_fit(c, kind)
        se = fisher_se(th, free, c.sum(1), kind, "d")
        left = (c[:JK_REPLICAS, None] - gk[:JK_REPLICAS]).reshape(-1, 32)
        tj, _, _ = _published_fit(left, kind, np.repeat(th[:JK_REPLICAS], inst.GROUPS, axis=0))
        tj = tj.reshape(JK_REPLICAS, inst.GROUPS, -1)
        jk = np.sqrt((inst.GROUPS - 1) / inst.GROUPS * np.sum((tj - tj.mean(1, keepdims=True)) ** 2, axis=1))
        both = np.fmax(se[:JK_REPLICAS], jk)
        row[kind] = {}
        for nm in ("m0", "m1"):
            v = col(th, nm)
            with np.errstate(divide="ignore", invalid="ignore"):
                z[kind, nm] = v / col(se, nm)
                zj[kind, nm] = v[:JK_REPLICAS] / col(both, nm)
            row[kind][nm] = _coverage_row(v, col(se, nm), dev, 31 - len(free), 0.0)
            w = _coverage_row(v[:JK_REPLICAS], col(both, nm), dev[:JK_REPLICAS], 31 - len(free), 0.0)
            row[kind][nm]["with_jackknife"] = {k: w[k] for k in ("mean_se", "within_1se", "within_3se", "flag_rate_3se")}
    for nm in ("m0", "m1"):
        f, fj = ((np.abs(a["prev_next", nm]) > 3) & (np.abs(a["prev", nm]) > 3) &
                 (np.sign(a["prev_next", nm]) == np.sign(a["prev", nm])) for a in (z, zj))
        row[f"rule_flag_rate_{nm}"] = [round(float(f.mean()), 4), round(float(fj.mean()), 4)]
    return row


BOUNDARY = (("E0", "6", "e1", 0.0, 0.0), ("E0", "6", "e1", 0.5, 0.0), ("E0", "6", "e1", 1.0, 5e-5), ("E0", "6", "e1", 2.0, None),
            ("E0", "50", "e1", 0.0, 0.0), ("E0", "50", "e1", 0.5, 0.0), ("E0", "132", "e1", 0.0, 0.0), ("E0R", "6", "e1", 0.0, 0.0),
            ("E0R", "50", "e1", 0.0, 0.0), ("E0R", "132", "e1", 0.0, 0.0), ("E0", "124", "e0", 0.0, 0.0), ("E0R", "124", "e0", 0.0, 0.0),
            ("E0", "6", "e0", 0.0, 0.0), ("E0R", "6", "e0", 0.0, 0.0),
            ("E0", "124", "e0", 0.0, 5e-5), ("E0R", "124", "e0", 0.0, 5e-5), ("E0", "6", "e0", 0.0, 5e-5), ("E0R", "6", "e0", 0.0, 5e-5))    # rate, fraction of its fitted value, m (None: -rate)


def coverage(tot: np.ndarray, truths: dict, fits: dict, keys: list) -> dict:
    """Replicas of the published fit on memoryless chains.

    "own model": the truth is the published fit itself without memory, so only the statistics and the
    boundaries are tested. "two leak classes": the truth of null_truths, so the bias enters as well, and both
    masks come from the same replicas, as the reading rule needs. The boundary rows set e1 (or e0) to a
    fraction of its fitted value. Fisher errors; the "with_jackknife" rows use the larger of Fisher and
    16-group jackknife, as published.
    """
    out: dict = {"units": "1e-5", "replicas": REPLICAS, "jackknife_replicas": JK_REPLICAS, "own_model": {}, "two_leak_classes": {},
                 "boundary": [], "nominal": {"within_1se": 0.683, "within_3se": 0.9973, "flag_rate_3se": 0.0027}}
    base = fits["prev_next"]["published form"][0]
    n_pn, n_all = tot[:, :, 0].sum(1), tot.sum((1, 2))
    null_t, _ = fit(tot[:, :, 0], _null(FREE_D) + ["rho"], put(DEFAULT, rho=0.2)[0], "prev_next", "d")
    points = [(null_t[i], n_pn[i]) for i in range(len(keys))]
    for run, q, what, frac, m in BOUNDARY:
        i = keys.index((run, q))
        rate = float(base[i, IX[what]]) * frac          # the fitted rate after a "0" with memory left free
        points.append((put(null_t[i], **{what: rate, "m" + what[1]: -rate if m is None else m})[0], n_pn[i]))
    own = _parallel(_own_model_task, [(k, th, n) for k, (th, n) in enumerate(points)])
    p3 = probs(truths["two leak classes"][0], "joint").reshape(-1, 32, 3)
    tasks = []
    for i in range(len(keys)):
        last = tot[i, :, 3].sum() / n_all[i]
        p = np.concatenate([p3[i] * (1 - last), p3[i].sum(1, keepdims=True) * last], axis=1).reshape(-1)
        tasks.append((i, p / p.sum(), n_all[i]))
    two = _parallel(_two_class_task, tasks)
    for i, (run, q) in enumerate(keys):
        out["own_model"].setdefault(run, {})[q] = own[i]
        out["two_leak_classes"].setdefault(run, {})[q] = two[i]
    for k, (run, q, what, _, _) in enumerate(BOUNDARY):
        th = points[len(keys) + k][0]
        out["boundary"].append({"run": run, "qubit": q, "true_rate": [what, round(float(th[IX[what]]) * 1e5, 2)],
                                **{"m" + what[1]: own[len(keys) + k]["m" + what[1]]}})
    rows = [r[nm] for r in own[:len(keys)] for nm in ("m0", "m1")]
    flags = [[r[f"rule_flag_rate_{nm}"][k] for r in two for nm in ("m0", "m1")] for k in (0, 1)]
    out["summary"] = {
        "own_model_within_1se": round(float(np.mean([r["within_1se"] for r in rows])), 3),
        "own_model_within_3se": round(float(np.mean([r["within_3se"] for r in rows])), 4),
        "own_model_lowest_within_3se": min(r["within_3se"] for r in rows),
        "expected_rule_flags_in_32_readings": round(sum(flags[0]), 2),
        "expected_rule_flags_in_32_readings_with_jackknife": round(sum(flags[1]), 2), "observed_rule_flags": 6}
    return out


# ---------------------------------------------------------------- T1 and the misread of |1>

def t1_table(readings: dict, layout: list, counts: dict) -> dict:
    """Decay per period and T1 per qubit and run (prev_next), with jackknife errors, against calibration."""
    out: dict = {"period_us": round(eig.FEZ_PERIOD_S * 1e6, 4),
                 "note": "decay per period in percent; superseded: one period over d1r - d1, the formula used until 24 December 2026",
                 "runs": {}}
    ratios: dict = {"corrected": [], "superseded": [], "without_pulse_correction": []}
    t1s: dict = {"corrected": [], "superseded": []}
    for run in RUNS:
        nulls = load(run, "report.json")["conditions"]["E0"]["per_qubit_null"]
        for q, phys in enumerate(layout):
            th = readings[run]["qubits"][str(phys)]["prev_next"]["params"]
            grp = counts[run][q][:, :, 0].astype(float)
            start = put(DEFAULT, **th)[0]
            tj, _ = fit(grp.sum(0) - grp, FREE_D + ["rho"], start, "prev_next", "d")
            v = col(tj, "d1r") - col(tj, "d0r")
            se = math.sqrt((inst.GROUPS - 1) / inst.GROUPS * float(np.sum((v - v.mean()) ** 2)))
            cal = nulls[q]["null"]["inputs"]["t1_s"]
            decay = inst.decay_per_period(th)
            new, old, raw = (inst.implied_t1(x) for x in (decay, th["d1r"] - th["d1"], th["d1r"]))
            out["runs"].setdefault(run, {})[str(phys)] = {
                "decay_per_period": pt(decay), "se": pt(se), "superseded_decay": pt(th["d1r"] - th["d1"]),
                "calibration_decay": pt(-math.expm1(-eig.FEZ_PERIOD_S / cal)),
                "t1_us": round(new * 1e6, 1), "t1_se_us": round(new * 1e6 * se / decay, 1), "superseded_t1_us": round(old * 1e6, 1),
                "t1_us_without_pulse_correction": round(raw * 1e6, 1), "calibration_t1_us": round(cal * 1e6, 1),
                "over_calibration": round(new / cal, 2), "superseded_over_calibration": round(old / cal, 2)}
            for k, x in (("corrected", new), ("superseded", old), ("without_pulse_correction", raw)):
                ratios[k].append(x / cal)
                if k in t1s:
                    t1s[k].append(x * 1e6)
    out["range_over_calibration"] = {k: [round(min(v), 2), round(max(v), 2)] for k, v in ratios.items()}
    out["range_us"] = {k: [round(min(v)), round(max(v))] for k, v in t1s.items()}
    return out


def misread_shares(fits: dict, counts: dict, keys: list) -> dict:
    """Shares of the misread of a freshly flipped |1>: stays in |1> (e1), decayed during the readout, failed flip.

    From the fit with decay before the pulse on prev_next, first order in the rates. "range" spans every
    variant with that convention on prev_next and in the joint fit (excitation in place of a pulse error at R
    included, where the failed-flip share takes its lower bound and an excitation before the flip the rest). Error: jackknife over 16 groups."""
    def shares(t):
        a, b, c = col(t, "e1"), col(t, "d1"), col(t, "gF")
        x = col(t, "c0")                                               # excitation before the pulse, then flipped to |0>
        s = a + b + c + x
        return np.stack([a / s, b / s, c / s, x / s, s], 1)
    t, _, free, conv = fits["prev_next"]["pre"]
    main = shares(t)
    alls = [shares(v[0]) for k in ("prev_next", "joint") for v in fits[k].values() if v[3] == "pre"]
    d = fits["prev_next"]["published form"][0]
    low = (col(d, "d0") + col(d, "d1") - col(d, "d1r") - col(d, "d0r")) / 2
    out: dict = {"note": "percent of the misread of a fresh |1>; total in percentage points; decayed_of_state_flipping is the "
                         "decayed share of the misreads that change the state"}
    for i, (run, q) in enumerate(keys):
        grp = counts[run][i % (len(keys) // len(RUNS))][:, :, 0].astype(float)
        tj, _ = fit(grp.sum(0) - grp, free, t[i], "prev_next", conv)
        sj = shares(tj)
        se = np.sqrt((inst.GROUPS - 1) / inst.GROUPS * np.sum((sj - sj.mean(0)) ** 2, axis=0))
        row = {"total_points": [pt(main[i, 4]), pt(se[4])]}
        for k, nm in enumerate(("stays_in_1", "decayed", "failed_flip")):
            row[nm] = {"percent": round(100 * main[i, k], 1), "se": round(100 * se[k], 1),
                       "range": [round(100 * min(a[i, k] for a in alls), 1), round(100 * max(a[i, k] for a in alls), 1)]}
        row["decayed_of_state_flipping"] = round(100 * main[i, 1] / (main[i, 1] + main[i, 2]), 1)
        row["failed_flip_probability"] = pt(col(t, "gF")[i])
        row["flip_minus_repeat_failure"] = pt(low[i])                  # gF - gR, holds with excitation as well
        out.setdefault(run, {})[q] = row
    return out


# ---------------------------------------------------------------- AS and AH

def _rate(hit: np.ndarray, keep: np.ndarray) -> tuple:
    p = float(hit[keep].mean())
    return p, math.sqrt(p * (1 - p) / keep.sum())


def heralding(layout: list, readings: dict) -> dict:
    """The AH and AS jobs of one session, split into the effect of the herald inside AH and the change between jobs."""
    with np.load(os.path.join(DATA, HERALD, "AH.npz")) as z:
        r, phi = z["r"], z["phi"] if "phi" in z.files else z["beta"] - z["alpha"]
    with np.load(os.path.join(DATA, HERALD, "AS.npz")) as z:
        ra, pa = z["r"], z["phi"] if "phi" in z.files else z["beta"] - z["alpha"]
    ref = load(HERALD, "herald_reading.json")
    as_runs = {run: load(run, "report.json")["conditions"]["AS"]["per_qubit"] for run in RUNS}
    out: dict = {"units": "percentage points", "per_qubit": {}}
    sel, job, d1, d0, first0 = [], [], [], [], []
    for q, phys in enumerate(layout):
        first, second = r[:, :, q, 0], r[:, :, q, 1]
        one = np.cos(phi[:, q, 1]) > 0                                 # phi = 0 flips to |1>
        aone = np.cos(pa[:, q, 0]) > 0
        herald = first == 1
        row: dict = {}
        for s, sets, asets, wrong in ((0, ~one, ~aone, -1), (1, one, aone, 1)):
            hit, keep = second[sets] == wrong, herald[sets]
            every, every_se = _rate(hit, np.ones_like(keep))
            chosen, chosen_se = _rate(hit, keep)
            # selection effect with a jackknife over the parameter sets (the two rates share shots)
            h, k = hit.sum(1).astype(float), keep.sum(1).astype(float)
            hk, n = (hit & keep).sum(1).astype(float), hit.shape[1]
            m = len(h)
            loo = (h.sum() - h) / ((m - 1) * n) - (hk.sum() - hk) / (k.sum() - k)
            s_se = math.sqrt((m - 1) / m * float(np.sum((loo - loo.mean()) ** 2)))
            ahit = ra[asets][:, :, q, 0] == wrong
            a, a_se = _rate(ahit, np.ones_like(ahit))
            row[f"e{s}"] = {"AS": [pt(a), pt(a_se)], "AH_second_all": [pt(every), pt(every_se)], "AH_second_heralded": [pt(chosen), pt(chosen_se)],
                            "selection": [pt(every - chosen), pt(s_se)], "between_jobs": [pt(a - every), pt(math.hypot(a_se, every_se))],
                            "published_difference": [pt(a - chosen), pt(math.hypot(a_se, chosen_se))]}
            if s == 1:
                row["AS_e1_by_quarter"] = [pt(np.mean(x)) for x in np.array_split(ahit, 4)]
                row["AH_heralded_e1_by_quarter"] = [pt(np.sum(x & y) / np.sum(y)) for x, y in zip(np.array_split(hit, 4), np.array_split(keep, 4))]
                sel.append((every - chosen, s_se))
                job.append((a - every, math.hypot(a_se, every_se)))
                d1.append((a - chosen, math.hypot(a_se, chosen_se)))
            else:
                d0.append((a - chosen, math.hypot(a_se, chosen_se), every - chosen, s_se))
        # the herald is itself a first readout of |0>: the same quantity as AS e0, in the other job
        f1, f1_se = _rate(~herald, np.ones_like(herald))
        row["first_readout_e0_in_AH"] = [pt(f1), pt(f1_se)]
        first0.append((row["e0"]["AS"][0] / 100 - f1, math.hypot(row["e0"]["AS"][1] / 100, f1_se)))
        row["AS_e1_sessions"] = {**{run: [pt(as_runs[run][q]["e1"][0]), pt(as_runs[run][q]["e1"][1])] for run in RUNS}, "AH session": row["e1"]["AS"]}
        row["in_chain_fresh_1"] = {run: [pt(readings[run]["qubits"][str(phys)]["prev_next"]["fresh1_misread"][k]) for k in ("value", "se")] for run in RUNS}
        out["per_qubit"][str(phys)] = row

    def pool(v, skip=None):
        w = [x for i, x in enumerate(v) if i != skip]
        return [pt(sum(x[0] for x in w) / len(w)), pt(math.sqrt(sum(x[1] ** 2 for x in w)) / len(w))]

    def chi2(v, skip=None):
        w = [x for i, x in enumerate(v) if i != skip]
        mean = sum(x[0] / x[1] ** 2 for x in w) / sum(1 / x[1] ** 2 for x in w)
        return [round(sum(((x[0] - mean) / x[1]) ** 2 for x in w), 1), len(w) - 1]

    six = layout.index(6)
    out["pooled"] = {"d1": pool(d1), "d1_without_6": pool(d1, six), "d1_chi2_equal": chi2(d1), "d1_chi2_equal_without_6": chi2(d1, six),
                     "selection_e1": pool(sel), "selection_e0": pool([(x[2], x[3]) for x in d0]), "between_jobs_e1": pool(job),
                     "between_jobs_e1_without_6": pool(job, six), "between_jobs_e1_chi2_zero_without_6":
                     [round(sum((x[0] / x[1]) ** 2 for i, x in enumerate(job) if i != six), 1), len(job) - 1],
                     "first_readout_e0_AS_minus_AH": pool(first0),
                     "first_readout_e0_AS_minus_AH_chi2_zero": [round(sum((x[0] / x[1]) ** 2 for x in first0), 1), len(first0)],
                     "largest_between_jobs": pt(max((x[0] for x in job), key=abs)),
                     "published_pooled_d1": [pt(x) for x in ref["readings"]["pooled_d1"]]}
    e0r = [(x["AH session"][0] - x["E0R"][0]) for x in (out["per_qubit"][str(p)]["AS_e1_sessions"] for p in layout)]
    out["change_E0R_to_AH_session"] = {str(p): round(v, 3) for p, v in zip(layout, e0r)}
    return out


def assignment(layout: list, readings: dict, tot: np.ndarray, herald: dict) -> dict:
    """AS first-readout rates and their in-chain counterparts (percentage points).

    in_chain_1: a |1> just flipped after a reported "0" (published fit, fresh1_misread; the F2 record).
    in_chain_0: a |0> kept through the repeat step after a reported "0", the pattern frequency
    P(R = "1" | x = "0", F1 = "1", F2 = "0") on prev_next. The fitted sum e0 + d0r + g0 q2 is not used for it,
    because on prev_next the leak rates are nuisance parameters. in_chain_1_raw is the frequency
    P(F2 = "0" | x = "1", F1 = "0")."""
    out: dict = {"units": "percentage points", "runs": {}, "AH_session": {}}
    for ir, run in enumerate(RUNS):
        rep = load(run, "report.json")["conditions"]["AS"]["per_qubit"]
        for q, phys in enumerate(layout):
            x = readings[run]["qubits"][str(phys)]["prev_next"]
            c = tot[ir * len(layout) + q, :, 0].reshape(2, 2, 2, 2, 2)
            f1 = x["fresh1_misread"]
            raw1, raw0 = c[1, 0, 0].sum() / c[1, 0].sum(), c[0, 1, 0, 1].sum() / c[0, 1, 0].sum()
            se0 = math.sqrt(raw0 * (1 - raw0) / c[0, 1, 0].sum())
            a0, a1 = rep[q]["e0"], rep[q]["e1"]
            out["runs"].setdefault(run, {})[str(phys)] = {
                "AS_e0": [pt(a0[0]), pt(a0[1])], "in_chain_0": [pt(raw0), pt(se0)],
                "AS_e1": [pt(a1[0]), pt(a1[1])], "in_chain_1": [pt(f1["value"]), pt(f1["se"])], "in_chain_1_raw": pt(raw1),
                "in_chain_minus_AS_e0": [pt(raw0 - a0[0]), pt(math.hypot(se0, a0[1]))],
                "in_chain_minus_AS_e1": [pt(f1["value"] - a1[0]), pt(math.hypot(f1["se"], a1[1]))]}
    for phys in layout:
        h = herald["per_qubit"][str(phys)]
        out["AH_session"][str(phys)] = {k: h[e][n] for k, e, n in (("AS_e0", "e0", "AS"), ("AS_e1", "e1", "AS"),
                                                                    ("heralded_e0", "e0", "AH_second_heralded"), ("heralded_e1", "e1", "AH_second_heralded"))}
    return out


# ---------------------------------------------------------------- self-tests

def selftest() -> tuple:
    """Checks of the batched model and fits against the instrument script, exact recovery, and T1."""
    bad, notes = [], {}

    def check(name, ok, detail=""):
        print(f"  {'ok  ' if ok else 'FAIL'} {name} {detail}", flush=True)
        if not ok:
            bad.append(f"{name} {detail}")

    rng = np.random.default_rng(SEED)
    worst = 0.0
    for kind in ("prev", "prev_next"):
        for _ in range(20):
            th = dict(inst.START, **{k: float(rng.uniform(0, 0.02)) for k in ("a0", "a1", "lam", "c0", "c1", "g0", "g1", "e0", "e1", "d0", "d1", "d0r", "d1r")},
                      m0=float(rng.uniform(-0.01, 0.01)), m1=float(rng.uniform(-0.01, 0.01)), q2=float(rng.uniform(0.5, 1)))
            worst = max(worst, float(np.max(np.abs(probs(put(DEFAULT, **th), kind)[0] - inst.probs(th, kind)))))
    check("batched model equals the instrument script's", worst < 1e-14, f"(largest difference {worst:.1e})")

    # exact patterns of a memoryless chain with decay split around the pulse: the published convention is biased
    # in m1 by about -e1 x (decay before the pulse), the "pre" convention returns zero
    th = put(DEFAULT, e0=3e-3, e1=8e-3, c1=0.016, d1=4e-3, d1r=4e-3, gF=5e-4, gR=5e-4, d0=0.0, d0r=0.0, g0=1e-4, g1=3e-4, rho=0.1)
    c = probs(th, "prev_next") * 6.7e6
    v = mask_variants(c, "prev_next")
    m_d, m_pre = float(col(v["published form"][0], "m1")[0]), float(col(v["pre"][0], "m1")[0])
    check("published convention is biased by -e1 x early decay", abs(m_d + 8e-3 * 0.016) < 4e-5, f"(m1 = {m_d:.2e}, expected {-8e-3 * 0.016:.2e})")
    check("decay before the pulse removes that bias", abs(m_pre) < 5e-6, f"(m1 = {m_pre:.1e})")

    # two leak classes, memory injected: the joint fit with two classes recovers it
    th = put(DEFAULT, e0=2e-3, e1=5e-3, c1=0.012, d1=3e-3, d1r=3e-3, gF=8e-4, gR=5e-4, d0=0.0, d0r=0.0, g0=1e-4, g1=5e-4, lam=5e-3, q2=0.98, fB=0.3,
             qB=0.6, ret=0.01, retB=0.2, cL=1e-3, cO=0.03, aL=0.8, aO=0.1, bL=0.2, bO=0.4)
    for m0, m1 in ((0.0, 0.0), (3e-4, -2e-4)):
        t = put(th, m0=m0, m1=m1)
        c96 = probs(t, "joint") * 7e6
        got = joint_variants(c96)["two classes, own returns"][0]
        err = max(abs(float(col(got, "m0")[0]) - m0), abs(float(col(got, "m1")[0]) - m1))
        check(f"joint fit recovers m0 = {m0:.0e}, m1 = {m1:.0e}", err < 5e-6, f"(largest error {err:.1e})")

    rows, failures = inst.t1_selftest()
    notes["t1"] = rows
    check("T1 of synthetic chains with known T1", not failures, "; ".join(failures))
    return bad, notes


def run_all(output: str | None) -> int:
    t0 = time.time()

    def stamp(what):
        print(f"[{time.time() - t0:5.0f} s] {what}", flush=True)

    bad, notes = selftest()
    stamp("self-tests done")
    readings = {run: load(run, "instrument_reading.json") for run in RUNS}
    layout = readings["E0"]["layout"]
    counts = {run: group_counts(run) for run in RUNS}
    for run in RUNS:
        for q, phys in enumerate(layout):
            c = counts[run][q].sum(0)
            for mask, got in (("prev", c.sum(1)), ("prev_next", c[:, 0])):
                if got.tolist() != readings[run]["qubits"][str(phys)][mask]["counts"]:
                    bad.append(f"{run} qubit {phys} {mask}: counts differ from instrument_reading.json")
    stamp("records counted")
    keys = [(run, str(p)) for run in RUNS for p in layout]
    syst, fits, tot = systematics(counts, readings, layout)
    for run, q in keys:                                                # same optimum as the published fit, or lower
        row = syst["runs"][run][q]
        if row["variants"]["prev_next"]["published form"]["deviance"] > row["published"]["deviance"] + 0.1:
            bad.append(f"{run} qubit {q}: refit deviance above the published fit")
    stamp("variants fitted")
    truths = null_truths(tot)
    bias = null_bias(tot, truths, keys)
    stamp("null bias done")
    cover = coverage(tot, truths, fits, keys)
    stamp("coverage done")
    herald = heralding(layout, readings)
    out = {"note": "Exploratory: every choice here was made after the data and after the review of 24 December 2026 "
                   "(analysis/cloud_run_eig_systematics.py). The limit rule was chosen after the data. Central values are those of "
                   "instrument_reading.json (prev_next mask), whose method was committed before it was applied. null_bias and "
                   "coverage are simulations, not data.",
           "selftest": {"status": "pass" if not bad else "fail", "failures": bad, **notes}, "t1": t1_table(readings, layout, counts),
           "systematics": syst, "null_bias": bias, "coverage": cover, "misread_of_one": misread_shares(fits, counts, keys),
           "heralding": herald, "assignment": assignment(layout, readings, tot, herald)}
    stamp("done")
    print("selftest:", out["selftest"]["status"], *bad, sep="\n  ")
    if output:
        with open(output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--output")
    args = ap.parse_args()
    if args.cmd == "selftest":
        bad, _ = selftest()
        print("selftest:", "pass" if not bad else "fail")
        return 0 if not bad else 1
    return run_all(args.output)


if __name__ == "__main__":
    sys.exit(main())
