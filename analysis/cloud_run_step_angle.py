#!/usr/bin/env python3
"""Angle dependence of the two-pulse step in the cloud-run records (exploratory).

Every statistic here was chosen after seeing the data. Nothing is
pre-registered.

A step is rz . sx . rz(phi) . sx . rz followed by a readout, with outcomes
x = +1 for "0" and x = -1 for "1". For ideal pulses
E[x_k | x_(k-1)] = -x_(k-1) cos(phi): phi = 0 flips, phi = pi repeats, and
phi = pi/2 or 3 pi/2 balances. The outcome-odd transfer of a step is

  T(phi) = (E[x_k | x_(k-1) = +1] - E[x_k | x_(k-1) = -1]) / 2.

The clean lag-1 covariance D of the balanced records is the mean of T(pi/2)
and T(3 pi/2) (the previous outcome is balanced, so covariance and transfer
agree to about 1e-4 of their value).

Linearity. If each pulse is one fixed linear map of the qubit and any
environment, up to its frame phase, phi enters through rz(phi) alone, which on
a two-level system holds only exp(0) and exp(+-i phi). A readout of any kind
that is linear in the state, with any memory of earlier outcomes and with
outcome-dependent pulses, then gives T(phi) = a0 + a1 cos(phi) + b1 sin(phi).
Two consequences are tested on the records:

  1. no cos(2 phi) or sin(2 phi) term in T (angle scan B0, ibm_kingston);
  2. D = a0 = [T(0) + T(pi)] / 2, the pole sum rule (E0 and E0R, ibm_fez),
     with flip and repeat records whose earlier readouts are alike.

A term D sin^2(phi) = D/2 - (D/2) cos(2 phi) breaks both. It needs a second
pulse whose action depends on its phase relative to the first, coherence with
a third level between the pulses, or pulses that depend on their absolute
phase (second order). An outcome rule that is nonlinear in the state, such as
the detector-anchored persistence of the design notes, also breaks both and is
tested apart (previous_step and the cos(4 phi) term). The records identify the
angular form. They do not identify its microscopic origin.

Sections of the output:
  selftest               exact gate algebra and sampled chains per mechanism
  B0_harmonics           harmonics 0 to 4 of T per qubit, control, halves, line fit
  relabel_split          D and its relabel-odd part per tagged condition
  previous_step          covariance after a balanced and after a flip step
  pole_sum_rule          D against the poles, with a leakage-only model
  first_record           first record of the shot against D

Errors are delete-one-set jackknife errors: a parameter set (400 shots with
one draw of the phases) is the independent unit.

  python analysis/cloud_run_step_angle.py --output analysis/cloud_run_step_angle.json
  python analysis/cloud_run_step_angle.py --selftest-only

Exits nonzero if a self-test fails or a pooled covariance does not reproduce
report.json. Needs NumPy. Reads data/cloudrun/ only; contacts no provider.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), "data", "cloudrun")
STATUS = "exploratory, chosen after seeing the data"
TWO_PI = 2.0 * math.pi
ORDERS = 4
HARMONICS = ["const"] + [f"{f}{j}" for j in range(1, ORDERS + 1) for f in ("cos", "sin")]
# condition name, run directory, file, block length
TAGGED = [("T0", "2026-10-15_followup", "T0", 6), ("T1", "2026-10-15_followup", "T1", 6),
          ("T2", "2026-10-15_followup", "T2", 6), ("F0", "2026-10-15_fezmini", "F0", 6),
          ("G0", "2026-10-15_fezrepeat_rerun", "G0", 6), ("G1", "2026-10-15_fezrepeat_rerun", "G1", 6),
          ("E0", "2026-11-19_eig", "E0", 8), ("E0R", "2026-11-19_eigrepeat", "E0", 8)]
B0_RUN = "2026-10-15_main"
POOL_QUBITS = (124, 144, 6, 59)  # the ibm_fez qubits with the largest D in E0, so a selected set
Z_TEST = 4.5                     # self-test tolerance, standard errors (fixed seeds)


# ---------------------------------------------------------------- helpers

def rnd(v, n: int = 6):
    """Round nested values for a stable JSON; no negative zeros."""
    if isinstance(v, dict):
        return {k: rnd(x, n) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [rnd(x, n) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), n) + 0.0
    if isinstance(v, np.integer):
        return int(v)
    return v


def jackknife(stat, tables):
    """stat maps summed tables (any leading axes) to (..., n). Returns value, set-level error."""
    tot = [t.sum(0) for t in tables]
    S = len(tables[0])
    J = stat(*[a - t for a, t in zip(tot, tables)])
    return stat(*tot), np.sqrt((S - 1) / S * ((J - J.mean(0)) ** 2).sum(0))


def pairs(names, val, se, n: int = 6):
    return {k: [rnd(float(a), n), rnd(float(b), n)] for k, a, b in zip(names, val, se)}


def line_fit(x, sx, y, sy) -> dict:
    """y = c + k x with errors on both axes (effective variance, iterated)."""
    x, sx, y, sy = (np.asarray(a, float) for a in (x, sx, y, sy))
    k = 1.0
    for _ in range(50):
        w = 1.0 / (sy ** 2 + (k * sx) ** 2)
        X = np.stack([np.ones_like(x), x], 1)
        C = np.linalg.inv(X.T @ (w[:, None] * X))
        c, k = C @ (X.T @ (w * y))
    chi2 = float((w * (y - c - k * x) ** 2).sum())
    dof = len(x) - 2
    return {"points": len(x), "slope": [rnd(k, 4), rnd(math.sqrt(C[1, 1]), 4)],
            "slope_se_scaled_by_scatter": rnd(math.sqrt(C[1, 1] * max(1.0, chi2 / dof)), 4),
            "intercept": [rnd(c), rnd(math.sqrt(C[0, 0]))], "chi2": rnd(chi2, 2), "dof": dof,
            "chi2_identity_y_equals_x": rnd(float(((y - x) ** 2 / (sx ** 2 + sy ** 2)).sum()), 2),
            "chi2_y_equals_zero": rnd(float((y ** 2 / sy ** 2).sum()), 2)}


def weighted_mean(v, s) -> dict:
    v, s = np.asarray(v, float), np.asarray(s, float)
    w = s ** -2
    m = float((w * v).sum() / w.sum())
    return {"value": [rnd(m), rnd(float(w.sum() ** -0.5))],
            "chi2": rnd(float((w * (v - m) ** 2).sum()), 2), "dof": len(v) - 1}


# ---------------------------------------------------------------- counting on packed bits

_LUT = np.array([bin(i).count("1") for i in range(1 << 16)], np.uint8)


def pack(r: np.ndarray) -> np.ndarray:
    """r (sets, shots, ..., K) of +-1 -> bits of (r = +1), (sets, ..., K, shots/16) uint16."""
    if r.shape[1] % 16:
        raise ValueError("shots per set must be a multiple of 16")
    b = np.moveaxis(np.packbits(r > 0, axis=1), 1, -1)
    return np.ascontiguousarray(b).view(np.uint16)


def pop(a: np.ndarray) -> np.ndarray:
    return _LUT[a].sum(-1, dtype=np.int64)


def pair_table(a, b, m, cls=None) -> np.ndarray:
    """Counts [set, class, previous (+,-), next (+,-)] over the pairs in mask m.

    a, b, m are packed (sets, n, words). cls (sets, n) is True for phi = pi/2;
    without it the class axis has length one.
    """
    n, na, nb, nab = pop(m), pop(m & a), pop(m & b), pop(m & a & b)
    t = np.stack([nab, na - nab, nb - nab, n - na - nb + nab], -1).reshape(n.shape + (2, 2))
    if cls is None:
        return t.sum(1)[:, None].astype(float)
    return np.stack([(t * c[..., None, None]).sum(1) for c in (cls, ~cls)], 1).astype(float)


def cond_mean(t):
    """Counts [..., previous, next] -> E[next | previous], [..., previous]."""
    return (t[..., 0] - t[..., 1]) / t.sum(-1)


def transfer(t):
    m = cond_mean(t)
    return 0.5 * (m[..., 0] - m[..., 1])


def split_stat(t):
    """Counts [..., class, previous, next] -> relabel statistics, see SPLIT_NAMES."""
    m = cond_mean(t)                         # [..., class, previous]
    cp, cm = 0.5 * (m[..., 0, 0] - m[..., 0, 1]), 0.5 * (m[..., 1, 0] - m[..., 1, 1])
    o0, o1 = 0.5 * (m[..., 0, 0] - m[..., 1, 0]), -0.5 * (m[..., 0, 1] - m[..., 1, 1])
    nc = t.sum((-1, -2))
    imb = (nc[..., 0] - nc[..., 1]) / nc.sum(-1)
    p = t.sum(-3)
    n = p.sum((-1, -2))
    mx = (p[..., 0, :].sum(-1) - p[..., 1, :].sum(-1)) / n
    my = (p[..., :, 0].sum(-1) - p[..., :, 1].sum(-1)) / n
    pooled = (p[..., 0, 0] + p[..., 1, 1] - p[..., 0, 1] - p[..., 1, 0]) / n - mx * my
    even, odd = 0.5 * (cp + cm), 0.5 * (cp - cm)
    return np.stack([cp, cm, even, odd, o0, o1, o0 - o1, imb, imb * odd, pooled, pooled - even], -1)


SPLIT_NAMES = ["class_pi_2", "class_3pi_2", "D_even", "odd", "odd_after_0", "odd_after_1",
               "odd_after_0_minus_after_1", "relabel_imbalance", "bias_on_pooled", "D_pooled",
               "D_pooled_minus_D_even"]


def block_view(X, phi, B):
    """X (sets, K, words), phi (sets, K) -> blocks, class, check-normal bits."""
    S, K, W = X.shape
    b = X.reshape(S, K // B, B, W)
    cls = np.sin(phi).reshape(S, K // B, B) > 0
    ok = (b[:, :, 4] ^ b[:, :, 3]) & ~(b[:, :, 5] ^ b[:, :, 3])
    return b, cls, ok


def tagged_tables(X, phi, B):
    """All count tables of one qubit in a leak-tagged chain."""
    b, cls, ok = block_view(X, phi, B)
    one = np.full_like(ok[:, :1], 0xFFFF)
    clean = ok & np.concatenate([one, ok[:, :-1]], 1)     # the report's mask: block 0 needs its own check only
    out = {"clean": sum(pair_table(b[:, :, j - 1], b[:, :, j], clean, cls[:, :, j]) for j in (1, 2, 3)),
           "inchain": sum(pair_table(b[:, 1:, j - 1], b[:, 1:, j], clean[:, 1:], cls[:, 1:, j]) for j in (1, 2, 3))}
    n1, N = pop(X[:, 0]), 16 * X.shape[-1]
    c0 = np.sin(phi[:, 0]) > 0
    f = np.stack([n1, N - n1], -1).astype(float)
    out["first"] = np.stack([f * c0[:, None], f * ~c0[:, None]], 1)
    pn = ok[:, :-2] & ok[:, 2:]                            # previous and next checks normal, own check unused
    cn = pn & ok[:, 1:-1]
    lo, pv, cl = b[:, 1:-1], b[:, :-2], cls[:, 1:-1]
    for tag, m in (("cn", cn), ("pn", pn)):
        t = [pair_table(pv[:, :, B - 1], lo[:, :, 0], m, cl[:, :, 0])]
        t += [pair_table(lo[:, :, j - 1], lo[:, :, j], m, cl[:, :, j]) for j in (1, 2, 3)]
        out[tag + "_bal"] = np.stack(t, 1)                 # [set, pair, class, previous, next]
    if B == 8:
        out["pn_pole"] = np.concatenate([pair_table(lo[:, :, j - 1], lo[:, :, j], pn) for j in (4, 5, 6, 7)], 1)
    return out


def context_stat(t):
    """cn_bal -> covariance after a flip step, after a balanced step, of the check record, difference."""
    d = transfer(t).mean(-1)                               # class mean, [..., pair]
    eq = 0.5 * (d[..., 1] + d[..., 2])
    return np.stack([d[..., 0], eq, d[..., 3], eq - d[..., 0]], -1)


CONTEXT_NAMES = ["after_flip_step", "after_balanced_step", "after_balanced_step_check_record",
                 "after_balanced_minus_after_flip"]


def pole_stat(bal, pole):
    """pn_bal, pn_pole -> D, step transfers at the poles, sum-rule violation."""
    d = transfer(bal).mean(-1)
    p = transfer(pole)                                     # F1, F2, R, P
    D = d[..., 1:4].mean(-1)
    mean = 0.5 * (p[..., 2] + p[..., 1])                   # both earlier readouts followed a flip step
    br = 0.5 * (p[..., 2] + 0.5 * (p[..., 1] + p[..., 3]))
    rp = 0.5 * (p[..., 2] + p[..., 3])
    return np.stack([D, p[..., 2], p[..., 1], p[..., 3], mean, D - mean, d[..., 0] - mean, br, D - br,
                     rp, D - rp], -1)


POLE_NAMES = ["D", "T_repeat", "T_flip_F2", "T_flip_P", "pole_mean", "violation", "violation_same_context",
              "pole_mean_flips_averaged", "violation_flips_averaged",
              "pole_mean_R_and_P_only", "violation_R_and_P_only"]


# ---------------------------------------------------------------- exact gate algebra

def pulse(c, eta: float) -> np.ndarray:
    """exp(-i G) of one sx on levels 0, 1, 2; c is the complex drive (1 = nominal), eta the 1-2 coupling."""
    c = np.asarray(c, complex)
    G = np.zeros(c.shape + (3, 3), complex)
    G[..., 0, 1], G[..., 1, 0] = 0.25 * math.pi * c, 0.25 * math.pi * c.conj()
    G[..., 1, 2], G[..., 2, 1] = eta * c, eta * c.conj()
    w, V = np.linalg.eigh(G)
    return (V * np.exp(-1j * w)[..., None, :]) @ np.swapaxes(V.conj(), -1, -2)


MODEL = dict(eps=0.0, phase0=0.0, phase1=0.0, mem=0.0, kappa=0.0, chi=0.0, eta=0.0, g0=0.0, g1=0.0,
             gdn=0.0, q2=1.0, t1=0.0, e0=0.0, e1=0.0)


def kernel(model: dict, phi) -> np.ndarray:
    """One step and readout: [..., 3 s + l, 3 r + l'], s and r report index (0 for +1), l level.

    A leaked level returns to |1> with probability gdn, the two pulses act
    (phase0 or phase1 is added to phi after a reported "0" or "1", and
    kappa exp(-i chi) of pulse 1's drive is added to pulse 2), then the readout: leak-in
    g0, g1; decay of |1> with probability t1 split evenly before and after the
    decision; misreads e0, e1; a leaked level reports "1" with probability q2;
    with probability mem the report repeats the previous one.
    """
    m = {**MODEL, **model}
    phi = np.asarray(phi, float)
    a = 1.0 + m["eps"]
    U1 = pulse(a, m["eta"])
    back = np.array([[1, 0, 0], [0, 1, 0], [0, m["gdn"], 1 - m["gdn"]]])
    leak = np.array([[1 - m["g0"], 0, m["g0"]], [0, 1 - m["g1"], m["g1"]], [0, 0, 1]])
    dec = np.array([[1, 0, 0], [0.5 * m["t1"], 1 - 0.5 * m["t1"], 0], [0, 0, 1]])
    plus = np.array([1 - m["e0"], m["e1"], 1 - m["q2"]])
    K = np.empty(phi.shape + (6, 6))
    for s in (0, 1):
        c2 = a * (np.exp(-1j * (phi + m[f"phase{s}"])) + m["kappa"] * np.exp(-1j * m["chi"]))
        step = np.swapaxes(np.abs(pulse(c2, m["eta"]) @ U1) ** 2, -1, -2)   # [..., from, to]
        rep = (1 - m["mem"]) * plus + m["mem"] * (s == 0)
        for r, p in enumerate((rep, 1 - rep)):
            K[..., 3 * s:3 * s + 3, 3 * r:3 * r + 3] = back @ step @ leak @ dec @ np.diag(p) @ dec
    return K


GRID = np.arange(64) * TWO_PI / 64
SIGN = np.repeat([1.0, -1.0], 3)


def fourier(T) -> np.ndarray:
    """Harmonics 0 to 4 of T on GRID, in the order of HARMONICS."""
    h = [T.mean()]
    for j in range(1, ORDERS + 1):
        h += [2 * (T * np.cos(j * GRID)).mean(), 2 * (T * np.sin(j * GRID)).mean()]
    return np.array(h)


def exact_harmonics(model: dict, K: int = 64) -> np.ndarray:
    """Harmonics of T(phi) at the probe steps of a B0 chain, averaged over positions."""
    Kg = kernel(model, GRID)
    Kb = kernel(model, np.array([0.5, 1.5]) * math.pi).mean(0)
    Ka = Kg.mean(0)
    v = np.eye(6)[0]
    acc = []
    for k in range(K):
        if k % 2 == 0:
            v = v @ Kb
            continue
        mean = [np.einsum("l,flr,r->f", v[i:i + 3] / v[i:i + 3].sum(), Kg[:, i:i + 3], SIGN) for i in (0, 3)]
        acc.append(0.5 * (mean[0] - mean[1]))
        v = v @ Ka
    return fourier(np.mean(acc, 0))


PROJ = [np.diag((SIGN == 1).astype(float)), np.diag((SIGN == -1).astype(float))]


class ExactEig:
    """Exact joint tables of the B B B B F F R P chain, with the masks used on the records."""

    def __init__(self, model: dict, blocks: int = 9):
        Kc = kernel(model, np.array([0.5, 1.5, 0.0, 1.0]) * math.pi)
        self.cls = Kc[:2]
        kb = Kc[:2].mean(0)
        self.steps = [kb] * 4 + [Kc[2], Kc[2], Kc[3], Kc[2]]
        self.blocks = blocks
        eye = np.eye(6)
        self.free = self.run(eye, own=False)
        self.norm = self.run(eye, own=True)

    def run(self, v, own, cls_at=None, cls=0, proj=None, pattern=((0, 1, 0), (1, 0, 1))):
        """Apply one block; own keeps the check patterns; proj {record: report index} projects."""
        out = 0.0
        for pat in (pattern if own else (None,)):
            w = v
            for j, K in enumerate(self.steps):
                w = w @ (self.cls[cls] if j == cls_at else K)
                if own and 3 <= j <= 5:
                    w = w @ PROJ[pat[j - 3]]
                if proj and j in proj:
                    w = w @ PROJ[proj[j]]
            out = out + w
        return out

    def leaked_fraction(self) -> float:
        v, f = np.eye(6)[0], []
        for _ in range(self.blocks):
            f.append(self.run(v, True, pattern=((1, 1, 1),)).sum())
            v = v @ self.free
        return float(np.mean(f))

    def tables(self):
        after = self.norm.sum(1)
        entry = np.zeros(6)
        v = np.eye(6)[0]
        for _ in range(self.blocks - 2):
            entry = entry + v @ self.norm      # state entering block b after a normal check in b - 1
            v = v @ self.free
        bal = {t: np.zeros((4, 2, 2, 2)) for t in ("cn", "pn")}
        pole = np.zeros((4, 2, 2))
        for u in (0, 1):
            for x in (0, 1):
                for tag, own in (("cn", True), ("pn", False)):
                    for c in (0, 1):
                        bal[tag][0, c, u, x] = 0.5 * self.run(entry @ PROJ[u], own, 0, c, {0: x}) @ after
                        for j in (1, 2, 3):
                            bal[tag][j, c, u, x] = 0.5 * self.run(entry, own, j, c, {j - 1: u, j: x}) @ after
                for i, j in enumerate((4, 5, 6, 7)):
                    pole[i, u, x] = self.run(entry, False, proj={j - 1: u, j: x}) @ after
        return bal["cn"], bal["pn"], pole


# ---------------------------------------------------------------- sampled chains

def sample_chain(model: dict, phi: np.ndarray, shots: int, rng) -> np.ndarray:
    """Reports (sets, shots, K) of a chain started in |0>, one phase draw per set."""
    S, K = phi.shape
    c = np.zeros((S, shots), np.int64)
    idx = np.arange(S)[:, None]
    out = np.empty((S, shots, K), np.int8)
    for k in range(K):
        cum = kernel(model, phi[:, k]).cumsum(-1)[..., :5]
        c = (rng.random((S, shots, 1)) >= cum[idx, c]).sum(-1)
        out[:, :, k] = np.where(c < 3, 1, -1)
    return out


def b0_phases(S, K, rng):
    phi = rng.uniform(0, TWO_PI, (S, K))
    phi[:, ::2] = 0.5 * math.pi + math.pi * (rng.random((S, (K + 1) // 2)) < 0.5)
    return phi


def eig_phases(S, blocks, rng):
    phi = np.zeros((S, blocks, 8))
    phi[:, :, :4] = 0.5 * math.pi + math.pi * (rng.random((S, blocks, 4)) < 0.5)
    phi[:, :, 6] = math.pi
    return phi.reshape(S, 8 * blocks)


# ---------------------------------------------------------------- angle-scan estimator

def design(phi):
    return np.stack([np.ones_like(phi)] + [f(j * phi) for j in range(1, ORDERS + 1) for f in (np.cos, np.sin)], -1)


def harmonic_tables(X, phi):
    """Per-set normal equations of T against the probe phase.

    Forward: balanced record -> probe record, T against the probe's own phase.
    Control: probe record -> next balanced record, T against the phase of the
    step before the earlier readout, with one extra column for the relabel sign.
    """
    K, N = X.shape[1], 16 * X.shape[-1]
    n1 = pop(X)
    nab = pop(X[:, :-1] & X[:, 1:])
    a, b = n1[:, :-1], n1[:, 1:]
    T = nab / a - (b - nab) / (N - a)                       # (E[x|+] - E[x|-]) / 2 from counts of "+"
    out = []
    for first, control in ((0, False), (1, True)):
        k = np.arange(first, K - 1, 2)
        H = design(phi[:, k if control else k + 1])
        if control:
            H = np.concatenate([H, np.sign(np.sin(phi[:, k + 1]))[..., None]], -1)
        out += [np.einsum("ski,skj->sij", H, H), np.einsum("ski,sk->si", H, T[:, k])]
    k = np.arange(0, K - 2, 2)                              # balanced -> balanced across one probe step
    nab = pop(X[:, k] & X[:, k + 2])
    T2 = nab / n1[:, k] - (n1[:, k + 2] - nab) / (N - n1[:, k])
    return out + [np.stack([T2.sum(1), np.full(len(T2), float(len(k)))], -1)]


def solve(A, b):
    return np.linalg.solve(A, b[..., None])[..., 0]


def b0_stat(A, b, Ac, bc, lag2):
    """Harmonics, equator and pole values, control harmonics, lag-2 transfer, pole value minus lag 2."""
    h, c = solve(A, b), solve(Ac, bc)
    pole, l2 = h[..., 0] + h[..., 3], lag2[..., 0] / lag2[..., 1]
    return np.concatenate([h, np.stack([h[..., 0] - h[..., 3], pole], -1), c[..., :9],
                           np.stack([l2, pole - l2], -1)], -1)


# ---------------------------------------------------------------- self-tests

LEAK = dict(g0=0.002, g1=0.006, gdn=0.03, q2=0.9)
MECHANISMS = [  # name, model, expects an order-2 term
    ("ideal pulses", {}, False),
    ("amplitude error of both pulses, 5%", dict(eps=0.05), False),
    ("fixed phase between the pulses, 0.03 rad", dict(phase0=0.03, phase1=0.03), False),
    ("outcome-dependent phase, 0.04 rad after 0 and -0.02 rad after 1", dict(phase0=0.04, phase1=-0.02), False),
    ("readout repeats the previous report with probability 0.03", dict(mem=0.03), False),
    ("leakage in the readout", LEAK, False),
    ("T1 during the readout, 5% per readout", dict(t1=0.05), False),
    ("leakage plus T1 during the readout", dict(LEAK, t1=0.05), False),
    ("pulse pair: 3% of pulse 1's drive adds to pulse 2 in phase", dict(kappa=0.03), True),
    ("pulse pair: 3% of pulse 1's drive adds to pulse 2 in quadrature", dict(kappa=0.03, chi=0.5 * math.pi), True),
    ("pulse pair (3%, in phase) with leakage plus T1", dict(LEAK, t1=0.05, kappa=0.03), True),
]


def random_linear_check(rng, trials: int = 200, env: int = 3) -> dict:
    """Random qubit-environment dynamics with outcome-dependent states, pulses and readout effects.

    Pulses are random unitaries on qubit times environment, the same for every phi. Both
    the state left by the previous readout, the pulses and the next readout depend on the previous outcome.
    """
    d = 2 * env

    def unitary():
        q, r = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
        return q * (np.diag(r) / np.abs(np.diag(r)))

    worst, worst_sum, first = 0.0, 0.0, 0.0
    rz = np.exp(1j * np.outer(GRID, np.repeat([0.0, 1.0], env)))
    for _ in range(trials):
        mean = []
        for _s in range(2):
            U1, U2 = unitary(), unitary()
            a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            rho = a @ a.conj().T
            rho = U1 @ (rho / np.trace(rho).real) @ U1.conj().T
            q = unitary()
            eff = U2.conj().T @ (q * rng.uniform(-1, 1, d)) @ q.conj().T @ U2
            mean.append(np.einsum("fi,ij,fj,ji->f", rz, rho, rz.conj(), eff).real)
        T = 0.5 * (mean[0] - mean[1])
        h = fourier(T)
        worst = max(worst, np.abs(h[3:]).max())
        first = max(first, np.abs(h[1:3]).max())
        worst_sum = max(worst_sum, abs(0.5 * (T[16] + T[48]) - 0.5 * (T[0] + T[32])))
    return {"trials": trials, "largest_order_1": rnd(first, 3), "largest_order_2_to_4": float(f"{worst:.0e}"),
            "largest_sum_rule_violation": float(f"{worst_sum:.0e}"), "_ok": worst < 1e-13 and worst_sum < 1e-13}


def third_level_route() -> dict:
    """Largest order-2 term of T from coherent passage through level 2, per leaked population."""
    out = []
    for eta in (0.02, 0.05, 0.1):
        U1, U2 = pulse(1.0, eta), pulse(np.exp(-1j * GRID), eta)
        p = float(np.abs(U1[2, 1]) ** 2)
        amp = 0.0
        for psi in GRID:                                    # phase of level 2 gained between the pulses
            P = np.abs(U2 @ (np.exp(1j * psi * np.array([0, 0, 1]))[:, None] * U1)) ** 2
            h = fourier(P[:, 0, 0] - P[:, 0, 1])            # level 2 reports "1", so E[x] = 2 P(level 0) - 1
            amp = max(amp, math.hypot(h[3], h[4]))
        out.append({"leakage_of_1_per_pulse": rnd(p, 7), "largest_order_2_amplitude": rnd(amp, 7),
                    "ratio": rnd(amp / p, 3)})
    return {"rows": out, "_ok": max(r["ratio"] for r in out) < 1.5}


def absolute_phase_route() -> dict:
    """Pulses whose amplitude depends on their own frame phase as 1 + b cos(2 theta), frame averaged."""
    out = []
    for b in (0.02, 0.05, 0.1):
        th = GRID[:, None]
        T = 0.0
        for al in GRID:
            U1 = pulse(np.exp(-1j * al) * (1 + b * math.cos(2 * al)), 0.0)
            U2 = pulse(np.exp(-1j * (al + th[:, 0])) * (1 + b * np.cos(2 * (al + th[:, 0]))), 0.0)
            P = np.abs(U2 @ U1) ** 2
            T = T + (P[:, 0, 0] - P[:, 1, 0]) / len(GRID)
        h = fourier(T)
        out.append({"amplitude_modulation": b, "cos2": rnd(h[3], 7), "cos2_over_b_squared": rnd(h[3] / b ** 2, 3)})
    r = [o["cos2_over_b_squared"] for o in out]
    return {"rows": out, "_ok": max(r) - min(r) < 0.1 * abs(r[0])}


def persistence_route() -> dict:
    """Outcome rule nonlinear in the state: excess w (1 - |cos phi|) after a balanced step (design template)."""
    grid = (np.arange(4096) + 0.5) * TWO_PI / 4096
    t = 1.0 - np.abs(np.cos(grid))
    c2, c4 = 2 * (t * np.cos(2 * grid)).mean(), 2 * (t * np.cos(4 * grid)).mean()
    return {"cos2_over_D": rnd(c2, 4), "cos4_over_D": rnd(c4, 4), "cos4_over_cos2": rnd(c4 / c2, 4),
            "_ok": abs(c2 + 4 / (3 * math.pi)) < 1e-5 and abs(c4 / c2 + 0.2) < 1e-5}


def misread_order_2(model) -> float:
    """Square of the memory strength: the earlier readout's own misreads differ between steps at this order."""
    return max(1e-9, model.get("mem", 0.0) ** 2)


def selftest_mechanism(args) -> dict:
    """Exact harmonics and E0 statistics of one mechanism, and the same from sampled chains."""
    i, (name, model, second) = args
    rng = np.random.default_rng([20261224, i])
    ex = exact_harmonics(model)
    phi = b0_phases(300, 64, rng)
    X = pack(sample_chain(model, phi, 400, rng))
    v, s = jackknife(b0_stat, harmonic_tables(X, phi))
    zh = np.abs(v[:9] - ex) / s[:9]
    # control: no order-2 or higher dependence on the phase of the step before the earlier readout
    zc = np.abs(v[14:20]) / s[14:20]
    cn, pn, pole = ExactEig(model).tables()
    exact = np.concatenate([context_stat(cn), pole_stat(pn, pole), split_stat(cn[1:3].sum(0))[2:6]])
    phi = eig_phases(300, 9, rng)
    t = tagged_tables(pack(sample_chain(model, phi, 400, rng)), phi, 8)

    def stat(a, b, c):
        split = split_stat(a[..., 1:3, :, :, :].sum(-4))[..., 2:6]
        return np.concatenate([context_stat(a), pole_stat(b, c), split], -1)

    w, e = jackknife(stat, [t["cn_bal"], t["pn_bal"], t["pn_pole"]])
    names = CONTEXT_NAMES + POLE_NAMES + SPLIT_NAMES[2:6]
    ze = np.abs(w - exact) / np.maximum(e, 1e-9)
    ze[np.abs(w - exact) < 1e-12] = 0.0
    get = dict(zip(names, exact))
    keep = ["after_flip_step", "after_balanced_step", "D", "pole_mean", "violation",
            "violation_flips_averaged", "violation_R_and_P_only",
            "odd", "odd_after_0", "odd_after_1"]
    order2 = math.hypot(ex[3], ex[4])
    fails = []
    if (order2 > 5e-3) != second or (not second and np.abs(ex[3:]).max() > 1e-12):
        fails.append("order-2 term")
    if zh.max() > Z_TEST or zc.max() > Z_TEST:
        fails.append("sampled angle scan against exact")
    if ze.max() > Z_TEST:
        fails.append("sampled tagged chain against exact")
    leaky = "g0" in model
    if not second and not leaky and abs(get["violation"]) > 1.5 * misread_order_2(model):
        fails.append("sum rule for two fixed maps")
    if model.get("kappa") and not model.get("chi") and abs(get["violation"] + model["kappa"]) > 0.1 * model["kappa"]:
        fails.append("sum-rule violation of the pulse pair")
    return {"mechanism": name, "model": rnd(model, 4), "order_2_term_present": bool(order2 > 5e-3),
            "exact_harmonics": dict(zip(HARMONICS, rnd(ex, 5))),
            "sampled_cos2": rnd([v[3], s[3]], 5), "sampled_sin2": rnd([v[4], s[4]], 5),
            "exact_tagged_chain": {k: rnd(get[k], 5) for k in keep},
            "sampled_tagged_chain": {k: rnd([w[names.index(k)], e[names.index(k)]], 5) for k in keep},
            "largest_z_sampled_against_exact": rnd(max(zh.max(), zc.max(), ze.max()), 2), "failed": fails}


def selftest(pool) -> tuple:
    rng = np.random.default_rng(20261224)
    rows = pool.map(selftest_mechanism, list(enumerate(MECHANISMS)), chunksize=1)
    # counting on packed bits against direct arithmetic
    r = np.where(rng.random((3, 32, 48)) < 0.4, 1, -1).astype(np.int8)
    m = rng.random((3, 32, 47)) < 0.7
    t = pair_table(pack(r)[:, :-1], pack(r)[:, 1:], pack(np.where(m, 1, -1)))[:, 0]
    direct = np.array([[[((r[s, :, :-1] == a) & (r[s, :, 1:] == b) & m[s]).sum() for b in (1, -1)]
                        for a in (1, -1)] for s in range(3)])
    # line fit on points with known slope
    x = np.linspace(-1, 1, 400)
    lf = line_fit(x + 0.02 * rng.normal(size=400), np.full(400, 0.02), 0.5 * x + 0.1 + 0.02 * rng.normal(size=400),
                  np.full(400, 0.02))
    extra = {"any_linear_memory": random_linear_check(rng), "coherence_with_third_level": third_level_route(),
             "pulses_depending_on_absolute_phase": absolute_phase_route(),
             "detector_anchored_persistence": persistence_route()}
    extra["any_linear_memory"]["meaning"] = (
        "random fixed pulse unitaries on qubit times a three-level environment, with state, pulses and readout "
        "depending on the previous outcome: orders 0 and 1 only, and the equator mean equals the pole mean")
    extra["coherence_with_third_level"]["meaning"] = (
        "the order-2 term is of the size of the leaked population per pulse (ratio column)")
    extra["pulses_depending_on_absolute_phase"]["meaning"] = (
        "an order-2 term appears at second order in the modulation; a pulse error, unrelated to the readout")
    extra["detector_anchored_persistence"]["meaning"] = (
        "an outcome rule that is nonlinear in the state also gives cos 2 phi, with a cos 4 phi term of -1/5 of it")
    fails = [f"{r['mechanism']}: {f}" for r in rows for f in r["failed"]]
    fails += [k for k, v in extra.items() if not v.pop("_ok")]
    if not np.array_equal(t, direct):
        fails.append("packed counting")
    if abs(lf["slope"][0] - 0.5) > Z_TEST * lf["slope"][1] or not 0.7 < lf["chi2"] / lf["dof"] < 1.3:
        fails.append("line fit")
    for r in rows:
        r["failed"] = r["failed"] or "none"
    return {"tolerance_standard_errors": Z_TEST, "mechanisms": rows, "other_routes": extra,
            "packed_counting_and_line_fit": "checked", "failed": fails or "none"}, fails


# ---------------------------------------------------------------- records

def load(run: str, cond: str):
    z = np.load(os.path.join(ROOT, run, cond + ".npz"), allow_pickle=False)
    r, phi = z["r"], np.mod(z["phi"], TWO_PI)
    if int((r == 1).sum()) + int((r == -1).sum()) != r.size:
        raise ValueError(f"{run}/{cond}: outcomes other than +1 and -1")
    with open(os.path.join(ROOT, run, "report.json"), encoding="utf-8") as fh:
        rep = json.load(fh)
    with open(os.path.join(ROOT, run, "manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    return pack(r), phi, rep, man


def analyze_b0() -> dict:
    X, phi, rep, _m = load(B0_RUN, "B0")
    lay = rep["layout"]
    out = {}
    for q, ph in enumerate(lay):
        t = harmonic_tables(X[:, q], phi[:, q])
        S = len(X)
        out[ph] = {"full": jackknife(b0_stat, t),
                   "halves": [jackknife(b0_stat, [a[h] for a in t])
                              for h in (slice(0, S // 2), slice(S // 2, S))]}
    return {"sets": len(X), "qubits": out}


def leak_model(X, phi, rep_q, t1_s, period_s) -> dict:
    """What leakage and T1 alone give for the sum rule, for this qubit's leaked-check fraction."""
    b, _c, _ok = block_view(X, phi, 8)
    lk = ~(b[:, :, 3] | b[:, :, 4] | b[:, :, 5])            # check reads "1, 1, 1"
    both = lk[:, :-2] & lk[:, 2:]
    n = pop(both).sum() * 3
    q2 = 1.0 - sum(int(pop(both & b[:, 1:-1, j]).sum()) for j in (0, 1, 2)) / n
    two = lk[:, :-2] & lk[:, 1:-1]
    persist = pop(two & lk[:, 2:]).sum() / pop(two).sum()
    gdn = 1.0 - min(1.0, persist / q2 ** 3) ** (1 / 8)
    target = rep_q["fraction_checks_leaked"]
    base = dict(gdn=gdn, q2=q2, t1=1 - math.exp(-period_s / t1_s), e0=0.003, e1=0.003)
    out = {"q2": rnd(q2, 3), "return_per_step": rnd(gdn, 4), "T1_calibration_us": rnd(1e6 * t1_s, 1)}
    for name, f0 in (("leak_in_from_1_only", 0.0), ("leak_in_equal_from_0_and_1", 1.0)):
        lo, hi = 0.0, 0.05
        for _ in range(24):
            g = 0.5 * (lo + hi)
            lo, hi = (g, hi) if ExactEig(dict(base, g1=g, g0=f0 * g)).leaked_fraction() < target else (lo, g)
        _cn, pn, pole = ExactEig(dict(base, g1=g, g0=f0 * g)).tables()
        v = dict(zip(POLE_NAMES, pole_stat(pn, pole)))
        out[name] = {"leak_in_per_readout": rnd(g, 5), "D": rnd(v["D"]), "pole_mean": rnd(v["pole_mean"]),
                     "violation": rnd(v["violation"])}
    return out


def analyze_tagged(args) -> dict:
    name, run, cond, B = args
    X, phi, rep, man = load(run, cond)
    br = man["build_report"]
    rq = rep["conditions"][cond]["per_qubit"]
    out = {}
    for q, ph in enumerate(br["layout"]):
        t = tagged_tables(X[:, q], phi[:, q], B)
        c = rq[q]["clean"]
        lag1 = c["lag1"] if "lag1" in c else c["B_lag1"]
        e = {"split": jackknife(split_stat, [t["clean"]]), "report": lag1,
             "D_fix_clean": rq[q].get("D_fix_clean", lag1),  # lag1 minus the amplitude term (at most 5e-5)
             "context": jackknife(context_stat, [t["cn_bal"]])}

        def first(f, c):
            m = cond_mean(c)                                # [..., class, previous]
            a0, a1 = m[..., :, 0].mean(-1), m[..., :, 1].mean(-1)
            x = ((f[..., 0] - f[..., 1]) / f.sum(-1)).mean(-1)
            return np.stack([x - 0.5 * (a0 + a1), 0.5 * (a0 - a1), x - a0], -1)

        e["first"] = jackknife(first, [t["first"], t["inchain"]])
        if B == 8:
            e["pole"] = jackknife(pole_stat, [t["pn_bal"], t["pn_pole"]])
            e["leak"] = leak_model(X[:, q], phi[:, q], rq[q], br["calibration"]["t1_s"][q],
                                   br["readout_s"] + 2 * br["sx_s"])
        out[ph] = e
    return {"name": name, "run": run, "backend": br["backend"], "sets": len(X), "qubits": out}


# ---------------------------------------------------------------- assembly

def assemble_b0(b0, t0) -> dict:
    qs = list(b0["qubits"])
    per = {}
    a2, s2, b2, sb2, a4, s4, d, sd, dif, sdif = ([] for _ in range(10))
    for ph in qs:
        e = b0["qubits"][ph]
        v, s = e["full"]
        D, sD = t0["qubits"][ph]["D_fix_clean"]
        z = (v[3] + 0.5 * D) / math.hypot(s[3], 0.5 * sD)
        per[str(ph)] = {
            "transfer_harmonics": pairs(HARMONICS, v[:9], s[:9]),
            "control_probe_to_balanced": pairs(HARMONICS, v[11:20], s[11:20]),
            "equator_value_const_minus_cos2": rnd([v[9], s[9]]), "pole_value_const_plus_cos2": rnd([v[10], s[10]]),
            "lag2_balanced_to_balanced": rnd([v[20], s[20]]), "pole_value_minus_lag2": rnd([v[21], s[21]]),
            "minus_half_D_clean_T0": rnd([-0.5 * D, 0.5 * sD]), "cos2_minus_prediction_z": rnd(z, 2),
            "order_2_amplitude": rnd(math.hypot(v[3], v[4])),
            "order_2_chi2_2dof": rnd((v[3] / s[3]) ** 2 + (v[4] / s[4]) ** 2, 1),
            "cos2_halves": [rnd([h[0][3], h[1][3]]) for h in e["halves"]],
            "sin2_halves": [rnd([h[0][4], h[1][4]]) for h in e["halves"]]}
        for lst, x in zip((a2, s2, b2, sb2, a4, s4, d, sd), (v[3], s[3], v[4], s[4], v[7], s[7], -0.5 * D, 0.5 * sD)):
            lst.append(x)
        h1, h2 = e["halves"]
        dif += [h1[0][3] - h2[0][3], h1[0][4] - h2[0][4]]
        sdif += [math.hypot(h1[1][3], h2[1][3]), math.hypot(h1[1][4], h2[1][4])]
    V = np.array([b0["qubits"][p]["full"][0] for p in qs])
    E = np.array([b0["qubits"][p]["full"][1] for p in qs])
    x34, c34 = (V[:, 5:9] / E[:, 5:9]) ** 2, (V[:, 14:20] / E[:, 14:20]) ** 2
    fit4 = line_fit(a2, s2, a4, s4)
    return {"run": B0_RUN, "condition": "B0", "sets": b0["sets"], "status": STATUS,
            "definition": "T(phi) = const + sum_j cos_j cos(j phi) + sin_j sin(j phi) at probe steps after a "
                          "balanced record; all records, no leak removal; control: probe record to next balanced "
                          "record, against the phase before the earlier readout. "
                          "The pole value holds every angle-independent carrier, leakage first; the lag-2 transfer "
                          "is the part of it that lasts two readouts",
            "per_qubit": per,
            "cos2_against_minus_half_D": line_fit(d, sd, a2, s2),
            "cos2_zero_on_all_qubits": {"chi2": rnd(float(((np.array(a2) / s2) ** 2).sum()), 1), "dof": 6},
            "sin2_zero_on_all_qubits": {"chi2": rnd(float(((np.array(b2) / sb2) ** 2).sum()), 1), "dof": 6},
            "orders_3_and_4_zero": {"chi2": rnd(float(x34.sum()), 1), "dof": int(x34.size),
                                    "largest": rnd(float(np.abs(V[:, 5:9]).max()))},
            "control_orders_2_to_4_zero": {"chi2": rnd(float(c34.sum()), 1), "dof": int(c34.size),
                                           "largest": rnd(float(np.abs(V[:, 14:20]).max()))},
            "halves_agree_cos2_sin2": {"chi2": rnd(float(((np.array(dif) / sdif) ** 2).sum()), 1), "dof": 12},
            "cos4_against_cos2": {"fit": fit4, "expected_slope_step_error": 0.0,
                                  "expected_slope_detector_anchored_persistence": -0.2}}


PREDICTIONS = {
    "detector_anchored_persistence": "zero after a flip step and D after a balanced step (needs both readouts on the "
                                     "equator); nonlinear in the state, so the linearity argument does not cover it",
    "carrier_of_the_previous_report": "D after either step, since the earlier report is a report in both cases; the "
                                      "poles then share the shift: pole mean = D, violation = 0",
    "angle_dependent_step_error": "D after either step, since the qubit's own state carries the outcome; no "
                                  "first-order shift at the poles: pole mean = 0, violation = D"}


def assemble(b0, tagged) -> dict:
    by = {t["name"]: t for t in tagged}
    split, ctx, pole, first = {}, {}, {}, []
    worst = 0.0
    for t in tagged:
        rows = {}
        for ph, e in t["qubits"].items():
            v, s = e["split"]
            rows[str(ph)] = {**pairs(SPLIT_NAMES, v, s), "clean_lag1_report_json": rnd(e["report"])}
            worst = max(worst, abs(float(v[SPLIT_NAMES.index("D_pooled")]) - e["report"][0]))
            f, sf = e["first"]
            first.append((t["name"], t["backend"], ph, f, sf))
        split[t["name"]] = {"run": t["run"], "backend": t["backend"], "sets": t["sets"], "per_qubit": rows}
    for nm in ("E0", "E0R"):
        ctx[nm] = {str(ph): pairs(CONTEXT_NAMES, *e["context"]) for ph, e in by[nm]["qubits"].items()}
        rows = {}
        for ph, e in by[nm]["qubits"].items():
            v, s = e["pole"]
            i, j = POLE_NAMES.index("violation"), POLE_NAMES.index("pole_mean")
            rows[str(ph)] = {**pairs(POLE_NAMES, v, s), "violation_z": rnd(float(v[i] / s[i]), 1),
                             "pole_mean_z": rnd(float(v[j] / s[j]), 1), "leakage_and_T1_only_model": e["leak"]}
        pole[nm] = rows

    def pooled(kind, names, key):
        i = names.index(key)
        out = {}
        for lab, runs in (("E0", ("E0",)), ("E0R", ("E0R",)), ("both", ("E0", "E0R"))):
            es = [by[r]["qubits"][q][kind] for r in runs for q in POOL_QUBITS]
            out[lab] = weighted_mean([e[0][i] for e in es], [e[1][i] for e in es])
        return out

    pole_all = {}
    for nm in ("E0", "E0R"):
        es = [by[nm]["qubits"][q]["pole"] for q in by[nm]["qubits"]]
        iD, iv = POLE_NAMES.index("D"), POLE_NAMES.index("violation")
        pole_all[nm] = line_fit([e[0][iD] for e in es], [e[1][iD] for e in es], [e[0][iv] for e in es],
                                [e[1][iv] for e in es])
        pole_all[nm]["note"] = ("violation against D over eight qubits; the two share the D estimate, so chi2 is "
                                "too small and chi2_y_equals_zero is the test of two fixed maps")

    def first_fit(rows):
        f, sf = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
        return line_fit(f[:, 1], sf[:, 1], f[:, 0], sf[:, 0])

    groups = {"all": first, "ibm_kingston": [r for r in first if r[1] == "ibm_kingston"],
              "ibm_fez_october": [r for r in first if r[0] in ("F0", "G0", "G1")],
              "ibm_fez_november": [r for r in first if r[0] in ("E0", "E0R")]}
    return {
        "B0_harmonics": assemble_b0(b0, by["T0"]),
        "relabel_split": {
            "status": STATUS,
            "definition": "clean pairs (own and previous check normal), lag 1 within a block. class_pi_2 and "
                          "class_3pi_2 are the transfers at the two balanced phases; D_even is their mean; odd is "
                          "half their difference, a phase offset of the pulse pair in rad; odd_after_0 and "
                          "odd_after_1 are the offsets after each outcome; relabel_imbalance is (n_pi_2 - n_3pi_2)/n "
                          "over the pairs used; bias_on_pooled = imbalance x odd",
            "largest_difference_of_D_pooled_from_report_json": rnd(worst, 7), "conditions": split},
        "previous_step": {
            "status": STATUS,
            "definition": "mask clean_next (previous, own and next check normal); class mean of the transfer into a "
                          "balanced record from the preceding record, which followed a flip step (last flip of the "
                          "previous block, first balanced record) or a balanced step (second and third records)",
            "predictions": PREDICTIONS, "per_qubit": ctx,
            "pooled_qubits": list(POOL_QUBITS),
            "pooled_note": "these four qubits were picked for their large D in E0",
            "pooled": {k: pooled("context", CONTEXT_NAMES, k) for k in
                       ("after_flip_step", "after_balanced_step", "after_balanced_minus_after_flip")}},
        "pole_sum_rule": {
            "status": STATUS,
            "derivation": "for two fixed maps T(phi) = a0 + a1 cos(phi) + b1 sin(phi). The balanced classes average "
                          "to a0 = D. T(0) = a0 + a1 (flip, near -1) and T(pi) = a0 - a1 (repeat, near +1), so "
                          "[T(0) + T(pi)]/2 = a0 as well. violation = D - [T(0) + T(pi)]/2 is zero for two fixed "
                          "maps and D for an error of the form D sin^2(phi). In general D = pole mean + violation: the "
                          "first term is open to leakage, amplitude errors and linear readout memory, the second is "
                          "the angle-dependent part",
            "mask": "previous and next check normal; the block's own check is not used, so balanced, repeat (R) and "
                    "flip (F2, P) records are selected alike",
            "choice_of_flip": "pole_mean = [T_repeat + T_flip_F2]/2. The earlier readout of R and of F2 followed a "
                              "flip step, that of P a repeat step. A readout that repeats the previous report "
                              "misreads after a flip and not after a repeat, so the earlier report of P describes "
                              "the state better and the cos(phi) parts cancel only between R and F2. The self-test "
                              "shows the cost: for that memory [T_repeat + T_flip_P]/2 is zero at first order and "
                              "the average over both flips shows half of it. Those two versions are listed "
                              "for comparison and cannot exclude such a memory alone. violation_same_context "
                              "replaces D by the balanced record that follows a flip step",
            "leakage_caveat": "a leak that starts and ends between the two checks passes the mask. It adds a "
                              "positive transfer at every angle, and unequal exposure at the balanced and pole "
                              "records shifts the violation. The model column gives the size for leakage and T1 "
                              "alone at the qubit's own leaked-check fraction, with one leaked level, exponential "
                              "return, the calibrated T1 and hand-set misreads of 0.003. Leakage raises the pole "
                              "mean and moves the violation by at most 1.4e-4, downward, in this model. Qubit 6 has the "
                              "largest pole mean, several times the model's value, so the split of its D into a "
                              "shared and an angle-dependent part is the least certain",
            "predictions": PREDICTIONS, "per_qubit": pole, "violation_against_D": pole_all,
            "pooled": {k: pooled("pole", POLE_NAMES, k) for k in
                       ("D", "pole_mean", "violation", "violation_same_context")}},
        "first_record": {
            "status": STATUS,
            "definition": "relabel-balanced mean of the first record of the shot minus the midpoint of the in-chain "
                          "means after 0 and after 1 (clean blocks after the first)",
            "prediction": "slope 1 against D if the qubit's state carries D; slope 0 if D needs an earlier readout",
            "caveat": "the default initialization is an active reset that itself contains a readout, so the first "
                      "record may have a hidden predecessor that read \"0\". This check alone is not decisive",
            "rows": [{"condition": n, "qubit": ph, "first_minus_midpoint": rnd([f[0], s[0]]), "D": rnd([f[1], s[1]]),
                      "first_minus_mean_after_0": rnd([f[2], s[2]])} for n, _b, ph, f, s in first],
            "fits": {k: first_fit(g) for k, g in groups.items()},
            "fits_note": "conditions share physical qubits, and per-qubit offsets of the first readout add scatter"},
    }, worst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output")
    ap.add_argument("--selftest-only", action="store_true")
    ap.add_argument("--processes", type=int, default=3)
    args = ap.parse_args()
    with Pool(max(1, min(3, args.processes))) as pool:
        tests, fails = selftest(pool)
        out = {"status": STATUS,
               "note": "records under data/cloudrun/ only; every value pair is [estimate, standard error] with a "
                       "delete-one-set jackknife error. The records identify the angular form of the step's error, "
                       "not its microscopic origin; a scan of a gap between the two pulses would address the origin",
               "selftest": tests}
        if not args.selftest_only:
            jobs = sorted(TAGGED, key=lambda t: -t[3])      # largest files first
            res = pool.map_async(analyze_tagged, jobs, chunksize=1)
            b0 = analyze_b0()
            order = [t[0] for t in TAGGED]
            tagged = sorted(res.get(), key=lambda t: order.index(t["name"]))
            data, worst = assemble(b0, tagged)
            out.update(data)
            if worst > 2e-6:
                fails.append(f"pooled covariance differs from report.json by {worst:.1e}")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
    for f in fails:
        print("FAILED:", f)
    print("self-tests:", "failed" if fails else "passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
