#!/usr/bin/env python3
"""Leakage onset in the leak-tagged chains, with false flags accounted for (exploratory).

Every data result here was chosen after seeing the data. Nothing is
pre-registered.

The tagged chains hold blocks B B B B F F (four balanced steps, two flips).
A block is flagged "leaked" when its last three records read 1, 1, 1. The raw
flagged fraction is a poor measure of leakage for two reasons:

  1. False flags. A qubit that never leaked reads 1, 1, 1 when |1> relaxes
     before each of the two flips (probability d^2/2 per check, d the decay
     probability per step, so it grows with the square of the delay), or when
     the first flip's "0" is misread as "1" (probability e0/2).
  2. It is a population. It depends on how long a leaked state lasts and on
     the buildup within a shot, and a leaked level that reads "0" part of the
     time is flagged with probability q2^3 only.

Leaks are counted here as onsets: p is the probability per step (two pulses,
one readout, one delay) that a computational qubit leaks. Three estimators:

  record   Likelihood of all records of a shot. Computational blocks have free,
           measured pattern probabilities and a free false-flag probability f.
           A leaked qubit reads "1" with probability q2 at every step and
           returns with probability rho per step. Leaks may start at any step.
           What separates a leak from a false flag is the balanced records:
           they all read "1" in a leak and are coin flips otherwise.
  check    Likelihood of the flagged / not-flagged sequence of a shot (two-state
           hidden Markov chain; free onset h and survival s per block,
           efficiency E, false-flag probability f, initial leaked population).
           Uses no balanced record.
  count    Closed form: P(flagged twice | previous check normal), divided by the
           persistence of a doubly flagged leak and by q2^3, after subtracting
           leaks that the previous check missed. Of limited use when q2^3 is
           small: it then subtracts two numbers of similar size.

"check" and "count" use the same flags and differ in how they treat missed
leaks; "record" adds the balanced records. Leaks that last only a step or two
cannot be told from false flags by any of them, so an onset is quoted only where
the leaks found last about a block or more (field "identified"). The two pictures compared are leak-in
per step only (p does not depend on the delay, ratio 1) and leak-in
proportional to elapsed time only (ratio = ratio of the step periods). Pulses
and readout occur once per step each, so "per step" cannot be split further.

Errors. The unit is a parameter set (400 shots). Counts use a delete-one-set
jackknife, likelihood fits its linearized form (score influence of each set).
Executions run over the sets first and the shot index second, so slow drift is
shared by all sets and the set jackknife misses it. A second jackknife over 20
blocks of the shot index (blocks of time) is reported beside it, and the larger
of the two is used for significance. The rate also varies between jobs; that
scatter is measured on repeated conditions and added in a separate column.

  python analysis/cloud_run_leak_onset.py --output analysis/cloud_run_leak_onset.json
  python analysis/cloud_run_leak_onset.py --selftest-only

Exits nonzero if a self-test fails or a raw fraction does not reproduce
report.json. Needs NumPy. Reads data/cloudrun/ only; contacts no provider.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cloud_run_followup as crf  # noqa: E402

DATA = os.path.join(os.path.dirname(HERE), "data", "cloudrun")
STATUS = "exploratory, chosen after seeing the data"
CONDITIONS = {"T0": "2026-10-15_followup", "T1": "2026-10-15_followup", "T2": "2026-10-15_followup",
              "F0": "2026-10-15_fezmini", "G0": "2026-10-15_fezrepeat_rerun", "G1": "2026-10-15_fezrepeat_rerun"}
EIG = {"E0": "2026-11-19_eig", "E0R": "2026-11-19_eigrepeat"}
PAIRS = (("T1", "T0"), ("G1", "G0"))
TIME_BLOCKS = 20
REP_DELAY_US = 250.0
SIGMA = 3.0


# ---------------------------------------------------------------- block codes

def codes_of(r: np.ndarray, block: int = 6) -> np.ndarray:
    """r (sets, shots, K), +1 = "0" -> code per block, first record in the highest bit, 1 = report "1"."""
    S, N, K = r.shape
    w = (1 << np.arange(block - 1, -1, -1)).astype(np.int32)
    return ((r.reshape(S, N, K // block, block) == -1) * w).sum(-1).astype(np.int16)


def bit_table(block: int) -> np.ndarray:
    return (np.arange(1 << block)[:, None] >> np.arange(block - 1, -1, -1)) & 1


def check_of_code(block: int) -> np.ndarray:
    """0 normal, 1 flagged, 2 other, for every block code (records 3, 4, 5)."""
    b = bit_table(block)
    c = 4 * b[:, 3] + 2 * b[:, 4] + b[:, 5]
    return np.where((c == 5) | (c == 2), 0, np.where(c == 7, 1, 2))


# ---------------------------------------------------------------- likelihood machinery

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))


def newton(fun, prior, u0, weights, steps):
    """Maximize sum(weights * fun(u)) + prior(u). Scoring steps from the outer
    product of the unit scores, then a central-difference Hessian. Returns u,
    unit scores (units, D), Hessian of the negative log likelihood, and the
    log likelihood."""
    u = np.array(u0, float)
    D, eps = len(u), 1e-3
    val = lambda v, l: float(weights @ l) + prior(v)
    lp = fun(u)
    tot = val(u, lp)
    for _ in range(60):
        G, gp = np.empty((len(lp), D)), np.empty(D)
        for i in range(D):
            v = u.copy()
            v[i] += eps
            G[:, i] = (fun(v) - lp) / eps
            gp[i] = (prior(v) - prior(u)) / eps
        step = np.linalg.solve((G * weights[:, None]).T @ G + 0.5 * np.eye(D), G.T @ weights + gp)
        step, t = np.clip(step, -1.5, 1.5), 1.0
        while True:
            l2 = fun(u + t * step)
            t2 = val(u + t * step, l2)
            if t2 > tot - 1e-9 or t < 1e-3:
                break
            t /= 3
        gain, u, lp, tot = t2 - tot, u + t * step, l2, t2
        if abs(gain) < 1e-5:
            break
    e = np.asarray(steps, float)
    up, dn = [], []
    for i in range(D):
        v = u.copy()
        v[i] += e[i]
        up.append(fun(v))
        v[i] -= 2 * e[i]
        dn.append(fun(v))
    L0, su, sd = float(weights @ lp), [float(weights @ x) for x in up], [float(weights @ x) for x in dn]
    G = np.stack([(up[i] - dn[i]) / (2 * e[i]) for i in range(D)], 1)
    H = 0.5 * np.eye(D)
    for i in range(D):
        H[i, i] -= (su[i] + sd[i] - 2 * L0) / e[i] ** 2
        for j in range(i):
            v = u.copy()
            v[i] += e[i]
            v[j] += e[j]
            H[i, j] = H[j, i] = -(float(weights @ fun(v)) - su[i] - su[j] + L0) / (e[i] * e[j])
    return u, G, H, L0


def cluster_se(psi: np.ndarray) -> np.ndarray:
    """psi (clusters, ...) influence sums -> linearized delete-one-cluster jackknife error."""
    n = len(psi)
    d = psi - psi.mean(0)
    return np.sqrt(n / (n - 1) * (d ** 2).sum(0))


def time_groups(shots: int) -> np.ndarray:
    return np.arange(shots) * TIME_BLOCKS // shots


# ---------------------------------------------------------------- estimator "record"

def computational_tables(codes: np.ndarray, block: int) -> np.ndarray:
    """Counts of block codes whose neighboring checks are normal (nearly leak-free)."""
    normal = check_of_code(block)[codes] == 0
    ok = np.ones(codes.shape, bool)
    ok[..., 1:] &= normal[..., :-1]
    ok[..., :-1] &= normal[..., 1:]
    return np.bincount(codes[ok], minlength=1 << block).astype(float)


def computational_emission(cnt: np.ndarray, block: int, f: float):
    """P(record | earlier records of the block) for a computational qubit, and
    P(record | the qubit has just returned to |1>). Measured, except the 1, 1, 1
    check, whose total probability is f."""
    B = bit_table(block)
    n = len(B)
    s = lambda m: cnt[m].sum()
    pc, back = np.zeros((block, n)), np.zeros((block, n))
    key = np.zeros(n, int)
    for j in range(4):
        new = 2 * key + B[:, j]
        pc[j] = np.bincount(new, cnt, minlength=2 << j)[new] / np.bincount(key, cnt, minlength=1 << j)[key]
        back[j], key = pc[j], new
    x, f1, f2 = B[:, 3], B[:, 4], B[:, 5]
    flagged = (x == 1) & (f1 == 1) & (f2 == 1)
    q = f / (s(x == 1) / cnt.sum())
    a = s((x == 1) & (f1 == 1) & (f2 == 0)) / (s(x == 1) - s(flagged))
    hi = a * (1 - q) + q  # P(F1 = 1 | x = 1)
    lo = s((x == 0) & (f1 == 1)) / s(x == 0)
    p1 = np.where(x == 1, hi, lo)
    cond = lambda xx, ff: s((x == xx) & (f1 == ff) & (f2 == 1)) / s((x == xx) & (f1 == ff))
    p2 = np.where(x == 1, np.where(f1 == 1, q / hi, cond(1, 0)), np.where(f1 == 1, cond(0, 1), cond(0, 0)))
    pc[4], pc[5] = np.where(f1 == 1, p1, 1 - p1), np.where(f2 == 1, p2, 1 - p2)
    back[4], back[5] = np.where(f1 == 1, hi, 1 - hi), np.where(f2 == 1, hi, 1 - hi)
    return pc, back


def block_transfer(cnt, block, g, rho, q2, f, w):
    """M[code, state before, state after], states computational and leaked. A leak
    after a record has probability g (1 + w) if it read "1" and g (1 - w) if "0"."""
    B = bit_table(block)
    pc, back = computational_emission(cnt, block, f)
    M = np.zeros((len(B), 2, 2))
    for start in (0, 1):
        C, L, R = np.full(len(B), 1.0 - start), np.full(len(B), float(start)), np.zeros(len(B))
        for j in range(block):
            C = C * pc[j] + R * back[j]
            L = L * np.where(B[:, j] == 1, q2, 1 - q2)
            new = C * g * (1 + w * (2 * B[:, j] - 1))
            C, R, L = C - new, L * rho, L * (1 - rho) + new
        M[:, start, 0], M[:, start, 1] = C + R, L
    return M


def fit_record(codes3: np.ndarray, block: int = 6, w: float = 1.0) -> dict:
    """Parameters ln g, logit rho, logit q2, ln f, logit p0 (initial leaked population)."""
    S, N, J = codes3.shape
    codes = codes3.reshape(-1, J)
    cnt = computational_tables(codes3, block)

    def fun(u):
        M = block_transfer(cnt, block, math.exp(u[0]), sigmoid(u[1]), sigmoid(u[2]), math.exp(u[3]), w)
        base = M[:, 0, 0]
        m01, m10, m11, lb = M[:, 0, 1] / base, M[:, 1, 0] / base, M[:, 1, 1] / base, np.log(base)
        p0 = sigmoid(u[4])
        a, b, l0 = np.full(len(codes), 1 - p0), np.full(len(codes), p0), np.zeros(len(codes))
        for j in range(J):
            c = codes[:, j]
            l0 += lb[c]
            a, b = a + b * m10[c], a * m01[c] + b * m11[c]
        return l0 + np.log(a + b)

    def prior(u):
        return 0.5 * (sum(math.log(sigmoid(u[i]) * sigmoid(-u[i])) for i in (1, 2, 4)) + u[3])

    u, G, H, _ = newton(fun, prior, [math.log(3e-4), -3.0, 3.0, math.log(4e-4), -6.0],
                        np.ones(len(codes)), [.03, .05, .05, .05, .1])
    psi = np.linalg.solve(H, G.T).T.reshape(S, N, -1)
    tg = time_groups(N)
    return _pack(u, psi.sum(1), np.stack([psi[:, tg == t].sum((0, 1)) for t in range(TIME_BLOCKS)]), block, "record")


# ---------------------------------------------------------------- estimator "check"

def fit_check(flag: np.ndarray, block: int = 6) -> dict:
    """flag (sets, shots, blocks) bool. Parameters ln h, logit s, logit E, ln f, logit p1."""
    S, N, J = flag.shape
    seq = (flag * (1 << np.arange(J))).sum(-1)
    pats, inv = np.unique(seq, return_inverse=True)
    inv = inv.reshape(S, N)
    bits = ((pats[:, None] >> np.arange(J)) & 1).astype(bool)

    def fun(u):
        h, s, E, f, p1 = math.exp(u[0]), sigmoid(u[1]), sigmoid(u[2]), math.exp(u[3]), sigmoid(u[4])
        a, b = np.full(len(pats), 1 - p1), np.full(len(pats), p1)
        for j in range(J):
            if j:
                a, b = a * (1 - h) + b * (1 - s), a * h + b * s
            a, b = a * np.where(bits[:, j], f, 1 - f), b * np.where(bits[:, j], E, 1 - E)
        return np.log(a + b)

    def prior(u):
        return 0.5 * (sum(math.log(sigmoid(u[i]) * sigmoid(-u[i])) for i in (1, 2, 4)) + u[3])

    wt = np.bincount(inv.ravel(), minlength=len(pats)).astype(float)
    starts = ([-6.5, 1.0, 2.0, -7.0, -6.0], [-6.0, 0.0, 0.5, -6.5, -5.0], [-6.0, 1.5, 0.0, -6.0, -5.0])
    best = max((newton(fun, prior, u0, wt, [.03, .05, .1, .05, .1]) for u0 in starts), key=lambda z: z[3])
    u, G, H, _ = best
    psi = np.linalg.solve(H, G.T).T[inv]
    tg = time_groups(N)
    return _pack(u, psi.sum(1), np.stack([psi[:, tg == t].sum((0, 1)) for t in range(TIME_BLOCKS)]), block, "check")


def onset_factor(s: float, block: int) -> float:
    """Leaks start uniformly over the block's steps and must last to its check:
    onsets per block found at the check = p * sum_k s^(k / block)."""
    return float(sum(s ** (k / block) for k in range(1, block + 1)))


def _pack(u, psi_set, psi_time, block, kind) -> dict:
    """Natural parameters with linearized jackknife influences (sets, and time blocks)."""
    lin = {}
    if kind == "record":
        val = {"ln_p": u[0], "rho": sigmoid(u[1]), "q2": sigmoid(u[2]), "f": math.exp(u[3]), "p0": sigmoid(u[4])}
        lin["ln_p"] = np.array([1.0, 0, 0, 0, 0])
        lin["rho"] = np.array([0, val["rho"] * (1 - val["rho"]), 0, 0, 0])
        lin["q2"] = np.array([0, 0, val["q2"] * (1 - val["q2"]), 0, 0])
        lin["p0"] = np.array([0, 0, 0, 0, val["p0"] * (1 - val["p0"])])
    else:
        s = sigmoid(u[1])
        lnk = lambda v: math.log(onset_factor(sigmoid(v), block))
        rho = lambda v: 1 - sigmoid(v) ** (1 / block)
        val = {"ln_p": u[0] - lnk(u[1]), "rho": rho(u[1]), "s": s, "E": sigmoid(u[2]), "f": math.exp(u[3]),
               "p1": sigmoid(u[4])}
        lin["ln_p"] = np.array([1.0, -(lnk(u[1] + 1e-4) - lnk(u[1] - 1e-4)) / 2e-4, 0, 0, 0])
        lin["rho"] = np.array([0, (rho(u[1] + 1e-4) - rho(u[1] - 1e-4)) / 2e-4, 0, 0, 0])
        lin["s"] = np.array([0, s * (1 - s), 0, 0, 0])
        lin["E"] = np.array([0, 0, val["E"] * (1 - val["E"]), 0, 0])
        lin["p1"] = np.array([0, 0, 0, 0, val["p1"] * (1 - val["p1"])])
    lin["f"] = np.array([0, 0, 0, val["f"], 0])
    return {"val": {k: float(v) for k, v in val.items()},
            "set": {k: psi_set @ c for k, c in lin.items()}, "time": {k: psi_time @ c for k, c in lin.items()}}


# ---------------------------------------------------------------- estimator "count" and raw fractions

COUNTS = ("blocks", "flag", "N", "NLL", "n_NLL", "LL", "LLL", "n_LL", "mid1", "mid", "P2", "n_P2", "P3", "n_P3",
          "Np", "x1", "110", "x0", "011", "N_mid", "first", "shots")


def count_table(codes: np.ndarray, block: int) -> np.ndarray:
    """(sets, time blocks, counts)."""
    st = check_of_code(block)[codes]
    L, Nn = st == 1, st == 0
    b3 = codes >> (block - 3)
    ones = np.array([bin(i).count("1") for i in range(8)])[b3]
    tail = (codes >> (block - 6)) & 7
    pn = Nn[..., :-1]
    t = tail[..., 1:]
    J = codes.shape[-1]
    z = np.zeros(codes.shape[:2])
    three = J >= 3
    LLp = L[..., :-1] & L[..., 1:]
    runs = L[..., :-2] & L[..., 1:-1] & L[..., 2:] if three else None
    sm = lambda a: a.sum(-1).astype(float)
    cols = [z + J, sm(L), sm(Nn),
            sm(Nn[..., :-2] & L[..., 1:-1] & L[..., 2:]) if three else z, sm(Nn[..., :-2]) if three else z,
            sm(LLp[..., :-1]) if three else z, sm(runs) if three else z, sm(LLp),
            sm(ones[..., 1:-1] * runs) if three else z, 3 * sm(runs) if three else z,
            sm(LLp), z + J - 1, sm(runs) if three else z, z + J - 2,
            sm(pn), sm(pn & (t >= 4)), sm(pn & (t == 6)), sm(pn & (t < 4)), sm(pn & (t == 3)), z,
            L[..., 0].astype(float), z + 1]
    c = np.stack(cols, -1)
    tg = time_groups(codes.shape[1])
    return np.stack([c[:, tg == g].sum(1) for g in range(TIME_BLOCKS)], 1)


def count_values(c: np.ndarray, f: float, block: int) -> np.ndarray:
    """Closed-form estimates from count sums c (..., counts); f is the false-flag
    probability used only for the small missed-leak subtraction."""
    k = {n: c[..., i] for i, n in enumerate(COUNTS)}
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = k["flag"] / k["blocks"]
        q2 = k["mid1"] / k["mid"]
        E = q2 ** 3
        stay = k["LLL"] / k["LL"]  # s E
        s = np.clip(stay / E, 1e-6, 1 - 1e-9)
        pop = np.clip(raw - f, 0, None) / E
        missed = pop * q2 * (1 - q2) / (k["N"] / k["blocks"]) * stay ** 2
        conf = k["NLL"] / k["n_NLL"]
        h = np.clip(conf - missed, 1e-12, None) / (stay * E)
        # a leak during the previous check's flips after x = "0" breaks that check's normal
        # pattern: one of the block's onset steps, the one farthest from the check, is lost
        kf = sum(s ** (j / block) for j in range(1, block))
        relax = 0.5 * (k["110"] / k["x1"]) * (k["011"] / k["x0"])
        persistent = (k["P2"] / k["n_P2"]) ** 2 / (k["P3"] / k["n_P3"])
        return np.stack([raw, np.log(h / kf), 1 - s ** (1 / block), q2, relax, persistent, k["first"] / k["shots"],
                         k["110"] / k["Np"], k["011"] / k["Np"], np.log(k["NLL"] / k["n_NLL"])], -1)


COUNT_NAMES = ("raw", "ln_p", "rho", "q2", "product_rule", "persistent", "first", "P110", "P011", "ln_conf")


def jackknife(fun, table: np.ndarray):
    """table (clusters, counts) -> value, influences (clusters, values) by exact delete-one."""
    tot = table.sum(0)
    n = len(table)
    with np.errstate(invalid="ignore", divide="ignore"):
        v, d = fun(tot), fun(tot - table)
        d = d - d.mean(0)
    return v, -d * (n - 1) / n


def fit_count(tab: np.ndarray, f: float, block: int) -> dict:
    fun = lambda c: count_values(c, f, block)
    v, ps = jackknife(fun, tab.sum(1))
    _, pt = jackknife(fun, tab.sum(0))
    return {"val": {k: float(v[i]) for i, k in enumerate(COUNT_NAMES)},
            "set": {k: ps[:, i] for i, k in enumerate(COUNT_NAMES)},
            "time": {k: pt[:, i] for i, k in enumerate(COUNT_NAMES)}}


def identified(e: dict, m: str) -> bool:
    """An onset estimate counts only if its leaks last (at least 30% survive a block),
    its error is below 25%, and flags of real leaks are seen: beyond 5 standard errors of the
    false-flag probability for "record", a tag efficiency above 0.25 for "check" and 0.5 for "count"."""
    v, p = e[m]["val"], est(e[m], "ln_p")
    if not (math.isfinite(v["ln_p"]) and se_max(p) < 0.25):
        return False
    if m == "check":
        return v["s"] > 0.3 and v["E"] > 0.25
    if m == "count":
        return (1 - v["rho"]) ** 6 > 0.3 and v["q2"] ** 3 > 0.5
    return (1 - v["rho"]) ** 6 > 0.3 and e["count"]["val"]["raw"] - v["f"] > 5 * se_max(est(e[m], "f"))


def est(e: dict, key: str) -> dict:
    return {"value": e["val"][key], "se_set": float(cluster_se(e["set"][key])),
            "se_time": float(cluster_se(e["time"][key]))}


def se_max(d: dict) -> float:
    return max(d["se_set"], d["se_time"])


# ---------------------------------------------------------------- carry-over between shots, first-block rule

def carry_table(end_flag, end_normal, first) -> np.ndarray:
    """Per preceding set: shots ending flagged twice, those followed by a flagged
    first check, shots ending normal twice, those followed by a flagged first check."""
    return np.stack([end_flag.sum(1), (end_flag & first).sum(1), end_normal.sum(1), (end_normal & first).sum(1)], -1).astype(float)


def carry_tables(chk: np.ndarray, other_first=None) -> dict:
    """chk (sets, shots, blocks) check classes, executions ordered over sets first."""
    end = (chk[..., -1] == 1) & (chk[..., -2] == 1)
    ok = (chk[..., -1] == 0) & (chk[..., -2] == 0)
    first = chk[..., 0] == 1
    out = {"next_execution": carry_table(end[:-1], ok[:-1], first[1:]),
           "second_next_execution": carry_table(end[:-2], ok[:-2], first[2:]),
           "control_next_shot_same_set": carry_table(end[:, :-1], ok[:, :-1], first[:, 1:])}
    if other_first is not None:
        out["control_other_qubit"] = carry_table(end[:-1], ok[:-1], other_first[1:])
    return out


def carry_estimate(tables: list, dets: list) -> dict:
    """Probability that a qubit leaked at the end of an execution starts the next
    one leaked: excess of flagged first checks after a doubly flagged end over a
    normal end, divided by det, the probability that a qubit leaked at the start
    is flagged at the first check. Several qubits are pooled by counts. The error is
    the larger of the jackknife over preceding sets and the Poisson error with at least one count."""
    n = min(len(t) for t in tables)
    tab = np.concatenate([t[:n] for t in tables], 1)
    det = np.asarray(dets, float)

    def fun(c):
        c = c.reshape(c.shape[:-1] + (len(tables), 4))
        base = c[..., 3] / np.maximum(c[..., 2], 1)
        return (c[..., 1] - c[..., 0] * base).sum(-1) / np.maximum((c[..., 0] * det).sum(-1), 1e-9)

    v, ps = jackknife(fun, tab)
    c = tab.sum(0).reshape(len(tables), 4)
    m, k = c[:, 0].sum(), c[:, 1].sum()
    poisson = math.sqrt(max(k, 1.0)) / max((c[:, 0] * det).sum(), 1e-9)
    return {"shots_ending_flagged_twice": int(m), "next_first_check_flagged": int(k),
            "expected_from_normal_ends": float((c[:, 0] * c[:, 3] / np.maximum(c[:, 2], 1)).sum()),
            "carry_probability": float(v), "se": max(float(cluster_se(ps)), poisson)}


def first_block_rule(r: np.ndarray, block: int = 6) -> dict:
    """Clean lag-1 covariance with the first block accepted on its own check (the
    code's rule) and with the first block never clean. The same for the clean
    fraction. Amplitude term (at most 7e-5, common to both) not subtracted."""
    S, N, K = r.shape
    nb = K // block
    st = crf.check_states(r, block)
    keep = crf.clean_blocks(st)
    strict = keep.copy()
    strict[..., 0] = False
    x = r.reshape(S, N, nb, block)[..., :4].astype(np.float64)
    a, b = x[..., :3], x[..., 1:]
    tabs = []
    for m in (keep, strict):
        w = m[..., None]
        tabs.append(np.stack([3.0 * m.sum((1, 2)), (a * w).sum((1, 2, 3)), (b * w).sum((1, 2, 3)),
                              (a * b * w).sum((1, 2, 3)), m.sum((1, 2)).astype(float)], -1))
    tab = np.concatenate(tabs + [np.full((S, 1), float(N))], -1)

    def fun(c):
        cov = lambda o: c[..., o + 3] / c[..., o] - c[..., o + 1] * c[..., o + 2] / c[..., o] ** 2
        d1, d2 = cov(0), cov(5)
        c1, c2 = c[..., 4] / (c[..., 10] * nb), c[..., 9] / (c[..., 10] * nb)
        c3 = c[..., 9] / (c[..., 10] * (nb - 1))
        return np.stack([d1, d2, d1 - d2, c1, c2, c3], -1)

    v, ps = jackknife(fun, tab)
    se = cluster_se(ps)
    names = ("D_first_block_on_own_check", "D_first_block_excluded", "D_difference",
             "clean_fraction_first_block_on_own_check", "clean_fraction_first_block_excluded",
             "clean_fraction_of_blocks_2_on")
    return {n: {"value": float(v[i]), "se_set": float(se[i])} for i, n in enumerate(names)}


# ---------------------------------------------------------------- one qubit, one condition

def flagged_buildup(p: float, rho: float, E: float, p0: float, J: int, block: int = 6) -> float:
    """Mean flagged fraction from real leaks over the J checks of a shot."""
    L, out = p0, []
    for k in range(J * block):
        if k % block == 5:
            out.append(L)
        L = L * (1 - rho) + (1 - L) * p
    return E * float(np.mean(out))


def analyze_codes(codes: np.ndarray, block: int = 6, record: bool = True, variants: bool = True) -> dict:
    flag = check_of_code(block)[codes] == 1
    out = {"check": fit_check(flag, block)}
    if record:
        out["record"] = fit_record(codes, block, 1.0)
        if variants:
            out["record_equal"] = fit_record(codes, block, 0.0)
    f = out["record" if record else "check"]["val"]["f"]
    out["count"] = fit_count(count_table(codes, block), f, block)
    return out


def _load(cond: str) -> np.ndarray:
    run = EIG.get(cond) or CONDITIONS[cond]
    with np.load(os.path.join(DATA, run, f"{'E0' if cond in EIG else cond}.npz")) as z:
        return z["r"]


def _manifest(cond: str) -> dict:
    with open(os.path.join(DATA, EIG.get(cond) or CONDITIONS[cond], "manifest.json"), encoding="utf-8") as fh:
        return json.load(fh)["build_report"]


def period_us(cond: str) -> float:
    b = _manifest(cond)
    lab = "E0" if cond in EIG else cond
    return (b["readout_s"] + 2 * b["sx_s"] + b[lab].get("delay_dt", 0) * b["dt_s"]) * 1e6


def job_condition(arg) -> dict:
    cond, q = arg
    r = _load(cond)
    codes = codes_of(r[:, :, q])
    e = analyze_codes(codes)
    chk = check_of_code(6)[codes]
    rec = e["record"]["val"]
    e["carry"] = carry_tables(chk, (codes_of(r[:, :, (q + 3) % r.shape[2], :6])[..., 0] & 7) == 7)
    e["det"] = rec["q2"] ** 3 * (1 - rec["rho"]) ** 5
    e["last_flag"] = float((chk[..., -1] == 1).mean())
    e["rule"] = first_block_rule(r[:, :, q])
    return e


def job_eig(cond: str) -> list:
    """E0, E0R: check and count estimators, whole run and per job (drift); carry-over."""
    r = _load(cond)
    with open(os.path.join(DATA, EIG[cond], "job.json"), encoding="utf-8") as fh:
        spans = [e[1] for j in json.load(fh)["jobs"] for e in j["entries"] if e[0] == "E0"]
    out = []
    for q in range(r.shape[2]):
        codes = codes_of(r[:, :, q], 8)
        chk = check_of_code(8)[codes]
        e = analyze_codes(codes, 8, record=False)
        e["parts"] = [est(fit_check(chk[a:b] == 1, 8), "ln_p") for a, b in spans]
        e["carry"] = carry_tables(chk)
        e["det"] = e["check"]["val"]["E"] * e["check"]["val"]["s"] ** (5 / 8)
        out.append(e)
    return out


# ---------------------------------------------------------------- synthetic chains

def simulate(S, N, J, period, rng, g_ro=0.0, idle=0.0, t1=250.0, e0=0.003, e1=0.003, q2=0.97,
             back=0.01, tau=150.0, carry=0.0, jitter=0.0, t1_sets=None):
    """Tagged chains (sets, shots, records). Per step: during the period |1> leaks at
    rate `idle` per us or relaxes, |2> returns to |1> at rate 1/tau; the pulses act;
    during the readout either state leaks with probability g_ro and |2> returns with
    probability `back`. Reports carry state-preserving misreads e0, e1. `carry`:
    probability that a shot starts leaked when the previous execution (set - 1,
    same shot) ended leaked. `jitter`: gamma-distributed leak rates per set.
    Returns outcomes and the true onsets per step of a computational qubit."""
    K = 6 * J
    n = S * N
    scale = np.ones(S) if not jitter else rng.gamma(1 / jitter ** 2, jitter ** 2, S)
    sc = np.repeat(scale, N).astype(np.float32)
    T1 = np.full(S, t1) if t1_sets is None else rng.choice(np.asarray(t1_sets, float), S)
    dec = np.repeat(-np.expm1(-period / T1), N).astype(np.float32)
    ret = -math.expm1(-period / tau)
    r = np.empty((n, K), np.int8)
    lev = np.zeros(n, np.int8)
    onsets = opp = 0
    for k in range(K):
        u = rng.random(n, np.float32)
        one, two = lev == 1, lev == 2
        opp += n - int(two.sum())
        pl = idle * period * sc
        up = one & (u < pl)
        lev[one & ~up & (u < pl + dec)] = 0
        lev[two & (u < ret)] = 1
        lev[up] = 2
        comp = lev < 2
        lev = np.where(comp, 1 - lev if k % 6 >= 4 else (rng.random(n, np.float32) < 0.5), lev).astype(np.int8)
        u = rng.random(n, np.float32)
        in_ro = comp & (u < g_ro * sc)
        lev[~comp & (u < back)] = 1
        lev[in_ro] = 2
        onsets += int(up.sum()) + int(in_ro.sum())
        u = rng.random(n, np.float32)
        r[:, k] = np.where(np.where(lev == 0, u < e0, np.where(lev == 1, u >= e1, u < q2)), -1, 1)
    r = r.reshape(S, N, K)
    if carry:  # splice: replay the opening of shots whose predecessor ended leaked
        end = lev.reshape(S, N) == 2
        hit = np.zeros((S, N), bool)
        hit[1:] = end[:-1] & (rng.random((S - 1, N)) < carry)
        m = int(hit.sum())
        left = np.minimum(rng.geometric(1 - (1 - ret) * (1 - back), m) - 1, K)
        rows = r[hit]
        for i in range(m):
            rows[i, :left[i]] = np.where(rng.random(left[i]) < q2, -1, 1)
        r[hit] = rows
    return r, onsets / opp


SCENARIOS = {
    "readout_only": dict(g_ro=3e-4),
    "idle_only": dict(idle=2.4e-4),
    "both": dict(g_ro=2e-4, idle=1.2e-4),
    "readout_only_strong_relaxation": dict(g_ro=1e-4, t1=75.0),
    "neither_strong_relaxation": dict(t1=75.0),
    "readout_only_poorly_read_level": dict(g_ro=6e-4, q2=0.75, e0=0.008),
    "outside_model_readout_only_t1_45_or_130us": dict(g_ro=3e-4, t1_sets=(45.0, 130.0)),
}
SIM_SETS = {"short": 200, "long": 110}
PER = {"short": 1.39, "long": 5.39}


def job_scenario(name: str) -> dict:
    out = {}
    for i, c in enumerate(("short", "long")):
        rng = np.random.default_rng([2026, list(SCENARIOS).index(name), i])
        r, truth = simulate(SIM_SETS[c], 400, 11, PER[c], rng, **SCENARIOS[name])
        e = analyze_codes(codes_of(r), variants=False)
        e["truth"] = truth
        out[c] = e
    return out


REPLICAS = 60


def job_coverage(kind: str) -> dict:
    """Pulls of ln p, ln(p ratio) and f over replicas. "plain": fixed rates.
    "jitter": leak rate varies by 40% between sets, which counting errors miss."""
    rows = []
    for i in range(REPLICAS):
        res = {}
        for j, c in enumerate(("short", "long")):
            rng = np.random.default_rng([77, ("plain", "jitter").index(kind), i, j])
            r, t = simulate(80, 200, 11, PER[c], rng, g_ro=3e-4, idle=1e-4, t1=120.0,
                            jitter=0.4 if kind == "jitter" else 0.0)
            res[c] = analyze_codes(codes_of(r), variants=False)
        rows.append([[res["short"][m]["val"]["ln_p"], est(res["short"][m], "ln_p")["se_set"],
                      res["long"][m]["val"]["ln_p"], est(res["long"][m], "ln_p")["se_set"]] for m in ("record", "check", "count")])
    a = np.array(rows)
    true = {c: math.log(3e-4 + 0.5 * 1e-4 * PER[c]) for c in PER}
    out = {}
    for m, name in enumerate(("record", "check", "count")):
        x = a[:, m]
        rat, se = x[:, 2] - x[:, 0], np.hypot(x[:, 1], x[:, 3])
        dev = rat - (true["long"] - true["short"])
        out[name] = {"replicas": len(x), "mean_bias_ln_p_short": float((x[:, 0] - true["short"]).mean()),
                     "mean_bias_ln_p_long": float((x[:, 2] - true["long"]).mean()),
                     "mean_bias_ln_ratio": float(dev.mean()), "scatter_ln_ratio": float(rat.std(ddof=1)),
                     "mean_quoted_se_ln_ratio": float(se.mean()),
                     "pull_sd_ln_ratio": float(((rat - rat.mean()) / se).std(ddof=1)),
                     "within_1_se": float((np.abs(dev) < se).mean()), "within_2_se": float((np.abs(dev) < 2 * se).mean())}
    return out


def job_carry(_=None) -> dict:
    out = {}
    for i, (name, c) in enumerate((("carry_0.12", 0.12), ("carry_0", 0.0))):
        rng = np.random.default_rng([5, i])
        r, _t = simulate(300, 400, 11, 1.39, rng, g_ro=6e-4, carry=c)
        codes = codes_of(r)
        chk = check_of_code(6)[codes]
        rec = fit_record(codes)["val"]
        det = rec["q2"] ** 3 * (1 - rec["rho"]) ** 5
        out[name] = {"truth": c, "initial_leaked_population_fit": rec["p0"],
                     **{k: carry_estimate([t], [det]) for k, t in carry_tables(chk).items()}}
    return out


def ratio_of(long_: dict, short: dict, m: str) -> dict:
    a, b = est(long_[m], "ln_p"), est(short[m], "ln_p")
    d = a["value"] - b["value"]
    return {"ln_ratio": d, "ratio": math.exp(d), "se_ln_set": math.hypot(a["se_set"], b["se_set"]),
            "se_ln_time": math.hypot(a["se_time"], b["se_time"]), "se_ln": math.hypot(se_max(a), se_max(b))}


class Check:
    def __init__(self):
        self.rows = []

    def __call__(self, name, ok, **info):
        self.rows.append({"check": name, "passed": bool(ok), **info})
        print(("PASS " if ok else "FAIL ") + name, info, flush=True)

    @property
    def ok(self):
        return all(r["passed"] for r in self.rows)


def selftest_report(res: dict) -> dict:
    chk = Check()
    per_ratio = PER["long"] / PER["short"]
    scen = {}
    for name in SCENARIOS:
        s, l = res[name]["short"], res[name]["long"]
        raw = l["count"]["val"]["raw"] / s["count"]["val"]["raw"]
        row = {"parameters": SCENARIOS[name], "true_onset_per_step": [s["truth"], l["truth"]], "raw_flagged_ratio": raw}
        true_ratio = l["truth"] / s["truth"] if s["truth"] else None
        row["true_onset_ratio"] = true_ratio
        for m in ("record", "check", "count"):
            row[m] = {"onset_per_step": [math.exp(x[m]["val"]["ln_p"]) for x in (s, l)], **ratio_of(l, s, m)}
        row["false_flag_probability"] = {m: [x[m]["val"]["f"] for x in (s, l)] for m in ("record", "check")}
        scen[name] = row
        if name.startswith("neither"):
            up = [math.exp(x["record"]["val"]["ln_p"]) * (1 - x["record"]["val"]["rho"]) ** 6 for x in (s, l)]
            chk(f"{name}: raw flagged fraction rises by more than 1.5, a false idle-time signal", raw > 1.5, raw_ratio=raw)
            chk(f"{name}: record onset of leaks that last a block below 1e-5 per step at both delays", max(up) < 1e-5, onset=up)
            chk(f"{name}: neither likelihood estimator marks an onset as identified",
                not any(identified(x, m) for x in (s, l) for m in ("record", "check")))
            rel = [abs(x["record"]["val"]["f"] / x["count"]["val"]["raw"] - 1) for x in (s, l)]
            chk(f"{name}: record fit assigns all flags to false flags within 3%", max(rel) < 0.03, relative=rel)
            continue
        if name.startswith("outside"):
            dev = row["record"]["ln_ratio"] - math.log(true_ratio)
            chk(f"{name}: ln ratio off by less than 0.25", abs(dev) < 0.25, deviation=dev)
            continue
        for m in ("record", "check", "count"):
            dev = row[m]["ln_ratio"] - math.log(true_ratio)
            want = not (m == "count" and name == "readout_only_poorly_read_level")  # tag efficiency 0.42
            chk(f"{name}: {m} onset ratio within 3 SE + 5% of truth, " + ("identified" if want else "marked as not identified"),
                (identified(s, m) and identified(l, m)) == want and abs(dev) < 3 * row[m]["se_ln_set"] + 0.05,
                ratio=row[m]["ratio"], truth=true_ratio, se_ln=row[m]["se_ln_set"])
        lev = [x["record"]["val"]["ln_p"] - math.log(x["truth"]) for x in (s, l)]
        chk(f"{name}: record onset within 3 SE + 6% of truth at both delays",
            all(abs(d) < 3 * est(x["record"], "ln_p")["se_set"] + 0.06 for d, x in zip(lev, (s, l))), deviation=lev)
        z = row["record"]["ln_ratio"] / row["record"]["se_ln_set"]
        z2 = (math.log(per_ratio) - row["record"]["ln_ratio"]) / row["record"]["se_ln_set"]
        if name.startswith("readout_only"):
            chk(f"{name}: no idle-time call", z < SIGMA and z2 > SIGMA, z_above_1=z, z_below_period_ratio=z2)
        if name == "idle_only":
            chk(f"{name}: idle-time call, no per-step call", z > SIGMA and z2 < SIGMA, z_above_1=z, z_below_period_ratio=z2)
        if name == "both":
            chk(f"{name}: both calls", z > SIGMA and z2 > SIGMA, z_above_1=z, z_below_period_ratio=z2)
    x = scen["readout_only_strong_relaxation"]
    chk("readout_only_strong_relaxation: raw ratio above 1.3 while the onset ratio is 1", x["raw_flagged_ratio"] > 1.3,
        raw_ratio=x["raw_flagged_ratio"])
    for kind in ("plain", "jitter"):
        for m, c in res["coverage_" + kind].items():
            tol = 0.08 if m != "count" else 0.12
            chk(f"coverage {kind}, {m}: pull SD of ln ratio in 0.75 to 1.25, bias below {tol}, 2 SE interval covers 88% or more",
                0.75 < c["pull_sd_ln_ratio"] < 1.25 and abs(c["mean_bias_ln_ratio"]) < tol and c["within_2_se"] >= 0.88, **c)
    c = res["carry"]
    a, b = c["carry_0.12"], c["carry_0"]
    chk("carry-over 0.12 recovered within 3 SE", abs(a["next_execution"]["carry_probability"] - 0.12) < 3 * a["next_execution"]["se"], **a["next_execution"])
    chk("no carry-over: zero within 3 SE", abs(b["next_execution"]["carry_probability"]) < 3 * b["next_execution"]["se"], **b["next_execution"])
    rng = np.random.default_rng(9)
    r, _t = simulate(40, 100, 11, 1.39, rng, g_ro=5e-4)
    mine = first_block_rule(r)["D_first_block_on_own_check"]["value"]
    ref = crf.tagged_statistics(r.reshape(-1, 66))["clean"]["lag1"][0]
    chk("first-block rule reproduces the repository's clean covariance", abs(mine - ref) < 1e-12, difference=abs(mine - ref) < 1e-12)
    return {"passed": chk.ok, "checks": chk.rows, "scenarios": scen, "coverage": {k: res["coverage_" + k] for k in ("plain", "jitter")},
            "carry_over": c}


# ---------------------------------------------------------------- data report

def between(x: np.ndarray, se: np.ndarray) -> dict:
    """Between-qubit scatter in excess of the errors (method of moments) and a random-effects mean."""
    w = 1 / se ** 2
    mu = (w * x).sum() / w.sum()
    chi2 = float((w * (x - mu) ** 2).sum())
    tau2 = max(0.0, (chi2 - (len(x) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w2 = 1 / (se ** 2 + tau2)
    return {"mean": float((w2 * x).sum() / w2.sum()), "se": float(w2.sum() ** -0.5), "chi2_common": chi2,
            "dof": len(x) - 1, "excess_sd": math.sqrt(tau2)}


def data_report(res: dict) -> dict:
    rep = {"status": STATUS, "conditions": {}}
    periods = {c: period_us(c) for c in list(CONDITIONS) + list(EIG)}
    for c in CONDITIONS:
        lay = _manifest(c)["layout"]
        with open(os.path.join(DATA, CONDITIONS[c], "report.json"), encoding="utf-8") as fh:
            old = json.load(fh)["conditions"][c]
        rows = []
        for q, e in enumerate(res[c]):
            rec, chk, cnt = e["record"], e["check"], e["count"]
            f, raw = rec["val"]["f"], cnt["val"]["raw"]
            # flagged share of real leaks: raw - f (1 - leaked population), population = real / q2^3
            real = lambda ff, eff: (raw - ff) / (1 - ff / eff)
            r_rec, r_chk = real(f, rec["val"]["q2"] ** 3), real(chk["val"]["f"], chk["val"]["E"])
            se_real = lambda k: float(math.hypot(cluster_se(e["count"][k]["raw"] - e["record"][k]["f"]), 0.0))
            # misread and relaxation parts of f: P(1,1,0) = (e0 + d)/2, f = e0/2 + d^2/2
            y = 0.5 * (cnt["val"]["P110"] + cnt["val"]["P011"])
            d = (1 - math.sqrt(max(0.0, 1 - 8 * max(y - f, 0.0)))) / 2
            row = {
                "qubit": lay[q],
                "raw_flagged_fraction": est(cnt, "raw"),
                "false_flag_probability_record": est(rec, "f"), "false_flag_probability_check": est(chk, "f"),
                "false_flag_two_relaxations": 0.5 * d * d, "false_flag_one_misread": f - 0.5 * d * d,
                "decay_probability_per_step": d,
                "false_flag_upper_bound_from_110_011_product_rule": est(cnt, "product_rule"),
                "false_share_of_flags_record": 1 - r_rec / raw, "false_share_of_flags_check": 1 - r_chk / raw,
                "corrected_flagged_fraction_record": {"value": r_rec, "se_set": se_real("set"), "se_time": se_real("time")},
                "corrected_flagged_fraction_check": r_chk,
                "persistent_flagged_fraction_P2sq_over_P3": est(cnt, "persistent"),
                "leaked_population_record": r_rec / rec["val"]["q2"] ** 3,
                "first_check_flagged_fraction": est(cnt, "first"),
                "q2_record": est(rec, "q2"), "q2_inside_flagged_runs": est(cnt, "q2"),
                "tag_efficiency_record": rec["val"]["q2"] ** 3, "tag_efficiency_check": est(chk, "E"),
                "onset": {}, "return": {}, "initial_leaked_population_record": est(rec, "p0"),
            }
            for m in ("record", "record_equal", "check", "count"):
                p = est(e[m], "ln_p")
                v = math.exp(p["value"])
                row["onset"][m] = {"per_step": v, "per_block": 6 * v, "relative_se_set": p["se_set"], "relative_se_time": p["se_time"],
                                   "identified": identified(e, "record" if m == "record_equal" else m)}
                g = est(e[m], "rho")
                tau = -periods[c] / math.log1p(-g["value"]) if 0 < g["value"] < 1 else float("nan")
                row["return"][m] = {"per_step": g, "duration_us": tau, "duration_us_se": tau * se_max(g) / max(g["value"], 1e-12)}
            row["matches_report_json"] = abs(raw - old["per_qubit"][q]["fraction_checks_leaked"]) < 1e-6
            rows.append(row)
        rep["conditions"][c] = {"period_us": periods[c], "checks_per_shot": 11 if c != "T2" else 3, "qubits": rows}
    # ---------------- drift between jobs
    drift = {}
    lnE = {c: [est(e["check"], "ln_p") for e in res[c]] for c in EIG}
    segs = np.array([[p["value"] for p in e["parts"]] for e in res["E0"]])
    sse = np.array([[p["se_set"] for p in e["parts"]] for e in res["E0"]])
    w = 1 / sse ** 2
    mu = (w * segs).sum(1, keepdims=True) / w.sum(1, keepdims=True)
    chi2 = (w * (segs - mu) ** 2).sum(1)
    dof = segs.shape[1] - 1
    denom = w.sum(1) - (w ** 2).sum(1) / w.sum(1)
    drift["E0_consecutive_jobs"] = {"qubits": _manifest("E0")["layout"], "jobs": segs.shape[1], "onset_per_step": np.exp(segs).tolist(),
                                    "chi2_constant": chi2.tolist(), "dof": dof, "chi2_total": float(chi2.sum()),
                                    "excess_sd_ln_p": math.sqrt(max(0.0, float(chi2.sum() - dof * len(chi2)) / float(denom.sum())))}

    def same_period(a, b, name):
        d = np.array([x["value"] - y["value"] for x, y in zip(a, b)])
        s = np.array([math.hypot(se_max(x), se_max(y)) for x, y in zip(a, b)])
        return {"pair": name, "ratio": np.exp(d).tolist(), "se_ln": s.tolist(), "chi2_no_change": float(((d / s) ** 2).sum()), "n": len(d),
                "excess_sd_ln_ratio": math.sqrt(max(0.0, float(((d / s) ** 2).sum() - len(d)) / float((1 / s ** 2).sum()))),
                "mean_ln_ratio": float(d.mean())}

    drift["E0R_over_E0_check"] = same_period(lnE["E0R"], lnE["E0"], "E0R/E0, about one hour apart, estimator check")
    for m in ("record", "check"):
        drift[f"G0_over_F0_{m}"] = same_period([est(e[m], "ln_p") for e in res["G0"]], [est(e[m], "ln_p") for e in res["F0"]],
                                               f"G0/F0, 29 minutes apart, estimator {m}")
    adj = math.sqrt(2) * drift["E0_consecutive_jobs"]["excess_sd_ln_p"]
    far = drift["G0_over_F0_record"]["excess_sd_ln_ratio"]
    drift["sd_ln_ratio_adjacent_jobs"] = adj
    drift["sd_ln_ratio_29_minutes"] = far
    drift["note"] = ("the two delays of each comparison ran back to back (T0, T1 in consecutive jobs; G0, G1 in one job), so the "
                     "adjacent-job scatter is the closer estimate and the 29-minute scatter a cautious one; "
                     "the adjacent-job scatter comes from ibm_fez only")
    rep["drift_between_runs"] = drift
    rep["eigenstate_runs"] = {c: [{"qubit": q, "onset_per_step_check": math.exp(e["check"]["val"]["ln_p"]),
                                   "relative_se": se_max(est(e["check"], "ln_p")), "onset_per_step_count": math.exp(e["count"]["val"]["ln_p"]),
                                   "raw_flagged_fraction": e["count"]["val"]["raw"], "false_flag_probability": est(e["check"], "f"),
                                   "false_share_of_flags": min(1.0, e["check"]["val"]["f"] / e["count"]["val"]["raw"])}
                                  for q, e in zip(_manifest(c)["layout"], res[c])] for c in EIG}
    # ---------------- ratios across delays
    comp = {}
    for lo, sh in PAIRS:
        P = periods[lo] / periods[sh]
        extra = periods[lo] - periods[sh]
        rows, lay = [], _manifest(lo)["layout"]
        for q in range(6):
            L, Sx = res[lo][q], res[sh][q]
            row = {"qubit": lay[q]}
            for m in ("record", "record_equal", "check", "count"):
                row[m] = ratio_of(L, Sx, m)
            model = 0.5 * abs(row["record_equal"]["ln_ratio"] - row["record"]["ln_ratio"])
            x = row["record"]["ln_ratio"]
            s1 = math.hypot(row["record"]["se_ln"], model)
            s2, s3 = math.hypot(s1, far), math.hypot(s1, adj)
            row["se_ln_with_model_choice"], row["se_ln_with_adjacent_drift"], row["se_ln_with_drift"] = s1, s3, s2
            row["z_above_readout_only"] = {"statistical": x / s1, "with_adjacent_drift": x / s3, "with_drift": x / s2, "check": row["check"]["ln_ratio"] / row["check"]["se_ln"],
                                           "count": row["count"]["ln_ratio"] / row["count"]["se_ln"]}
            row["z_below_time_only"] = {"statistical": (math.log(P) - x) / s1, "with_drift": (math.log(P) - x) / s2}
            d = row["check"]["ln_ratio"] - x
            sdif = math.hypot(row["check"]["se_ln"], row["record"]["se_ln"])
            row["record_and_check_agree_within_2_combined_se"] = bool(abs(d) < 2 * sdif)
            row["check_minus_record_ln"] = {"value": d, "combined_se": sdif}
            ps, pl = math.exp(Sx["record"]["val"]["ln_p"]), math.exp(L["record"]["val"]["ln_p"])
            row["added_onset_per_us_of_delay"] = {"value": (pl - ps) / extra, "se": math.hypot(pl * se_max(est(L["record"], "ln_p")), ps * se_max(est(Sx["record"], "ln_p"))) / extra}
            row["idle_share_at_short_period"] = {"value": (math.exp(x) - 1) / (P - 1), "se": math.exp(x) * s1 / (P - 1), "se_with_drift": math.exp(x) * s2 / (P - 1)}
            up = {k: row["z_above_readout_only"][k] for k in ("statistical", "with_drift", "check")}
            if up["statistical"] > SIGMA and up["check"] > SIGMA:
                call = "idle-time contribution" + ("" if up["with_drift"] > SIGMA else ", not beyond drift between runs")
            elif up["statistical"] < -SIGMA and up["check"] < -SIGMA:
                call = "onset falls with delay" + ("" if up["with_drift"] < -SIGMA else ", not beyond drift between runs")
            elif min(up["statistical"], up["check"]) > SIGMA or max(abs(up["statistical"]), abs(up["check"])) > SIGMA:
                call = "marginal, beyond 3 SE in one of two estimators"
            else:
                call = "no significant change with delay, not separated"
            row["idle_time_call"] = call
            row["per_step_contribution"] = bool(row["z_below_time_only"]["with_drift"] > SIGMA)
            # flagged fraction expected at the long delay from the short-delay onset
            rl, E = L["record"]["val"], L["record"]["val"]["q2"] ** 3
            base = flagged_buildup(ps, Sx["record"]["val"]["rho"], Sx["record"]["val"]["q2"] ** 3, Sx["record"]["val"]["p0"], 11)
            row["flagged_fraction_ratio"] = {
                "raw": L["count"]["val"]["raw"] / Sx["count"]["val"]["raw"],
                "corrected_record": rep["conditions"][lo]["qubits"][q]["corrected_flagged_fraction_record"]["value"] / rep["conditions"][sh]["qubits"][q]["corrected_flagged_fraction_record"]["value"],
                "corrected_check": rep["conditions"][lo]["qubits"][q]["corrected_flagged_fraction_check"] / rep["conditions"][sh]["qubits"][q]["corrected_flagged_fraction_check"],
                "expected_readout_only": flagged_buildup(ps, rl["rho"], E, rl["p0"], 11) / base,
                "expected_time_only": flagged_buildup(ps * P, rl["rho"], E, rl["p0"], 11) / base}
            fr = row["flagged_fraction_ratio"]
            for k in ("raw", "corrected_record"):
                fr[f"{k}_closer_to"] = "time only" if 2 * math.log(fr[k]) > math.log(fr["expected_readout_only"] * fr["expected_time_only"]) else "readout only"
            # return: per-step part and elapsed-time part from the two delays
            hz = [-math.log1p(-x_["record"]["val"]["rho"]) for x_ in (Sx, L)]
            hs = [se_max(est(x_["record"], "rho")) for x_ in (Sx, L)]
            rate = (hz[1] - hz[0]) / extra
            row["leaked_state_return"] = {"per_us": rate, "per_us_se": math.hypot(*hs) / extra, "idle_lifetime_us": 1 / rate if rate > 0 else None,
                                          "per_step": hz[0] - rate * periods[sh],
                                          "per_step_se": math.hypot(hs[0] * (1 + periods[sh] / extra), hs[1] * periods[sh] / extra)}
            rows.append(row)
        pool = {}
        for m in ("record", "check", "count"):
            x = np.array([r[m]["ln_ratio"] for r in rows])
            s = np.array([r[m]["se_ln"] for r in rows])
            joint = [cluster_se(np.mean([res[c][q][m][k]["ln_p"] for q in range(6)], axis=0)) for c in (lo, sh) for k in ("set", "time")]
            se = math.hypot(max(joint[0], joint[1]), max(joint[2], joint[3]))
            pool[m] = {"geometric_mean_ratio": math.exp(x.mean()), "se_ln_joint_jackknife": se, "sd_between_qubits_ln": float(x.std(ddof=1)),
                       "random_effects": between(x, s)}
        z = lambda k, sgn: sum(1 for r in rows if sgn * r["z_above_readout_only"][k] > SIGMA)
        comp[f"{lo}/{sh}"] = {"steps_per_block": [6, 6], "time_per_block_us": [6 * periods[sh], 6 * periods[lo]],
                              "expected_onset_ratio_readout_only": 1.0, "expected_onset_ratio_time_only": P, "qubits": rows, "pooled": pool,
                              "counts": {k: {"above_1_by_3_se": z(k, 1), "below_1_by_3_se": z(k, -1)} for k in ("statistical", "with_adjacent_drift", "with_drift", "check", "count")},
                              "per_step_contribution_beyond_3_se_with_drift": sum(r["per_step_contribution"] for r in rows),
                              "flagged_fraction_closer_to_time_only": {k: sum(r["flagged_fraction_ratio"][f"{k}_closer_to"] == "time only" for r in rows) for k in ("raw", "corrected_record")}}
    rep["ratios_across_delays"] = comp
    allx = [(r["record"]["ln_ratio"], r["se_ln_with_model_choice"]) for c in comp.values() for r in c["qubits"]]
    rep["twelve_qubits"] = {"random_effects_ln_ratio_record": between(*map(np.array, zip(*allx))),
                            "above_1_by_3_se": {k: sum(c["counts"][k]["above_1_by_3_se"] for c in comp.values()) for k in ("statistical", "with_adjacent_drift", "with_drift", "check", "count")},
                            "below_1_by_3_se": {k: sum(c["counts"][k]["below_1_by_3_se"] for c in comp.values()) for k in ("statistical", "with_adjacent_drift", "with_drift", "check", "count")},
                            "both_estimators_above": sum(r["idle_time_call"].startswith("idle") for c in comp.values() for r in c["qubits"]),
                            "both_estimators_above_and_beyond_drift": sum(r["idle_time_call"] == "idle-time contribution" for c in comp.values() for r in c["qubits"])}
    # ---------------- carry-over and first-block rule
    carry, rule = {}, {}
    for c in list(CONDITIONS) + list(EIG):
        lay = _manifest(c)["layout"]
        if c != "T2":  # its doubly flagged ends are mostly false flags
            rows = []
            for q, e in enumerate(res[c]):
                row = {"qubit": lay[q], **{k: carry_estimate([t], [e["det"]]) for k, t in e["carry"].items()}}
                cp, se = row["next_execution"]["carry_probability"], row["next_execution"]["se"]
                row["equivalent_lifetime_us"] = -REP_DELAY_US / math.log(cp) if cp > 2 * se and cp < 1 else None
                if "record" in e:
                    v = e["record"]["val"]
                    row["initial_leaked_population_expected_from_carry"] = cp * max(e["last_flag"] - v["f"], 0.0) / v["q2"] ** 3
                    row["initial_leaked_population_fitted"] = est(e["record"], "p0")
                rows.append(row)
            carry[c] = {"qubits": rows, "pooled_counts": {k: carry_estimate([e["carry"][k] for e in res[c]], [e["det"] for e in res[c]]) for k in res[c][0]["carry"]},
                        "qubits_beyond_3_se": sum(r["next_execution"]["carry_probability"] > SIGMA * r["next_execution"]["se"] for r in rows)}
        if c in EIG:
            continue
        rr = [{"qubit": lay[q], **e["rule"]} for q, e in enumerate(res[c])]
        d = np.array([r["D_difference"]["value"] for r in rr])
        z = np.array([abs(r["D_difference"]["value"]) / r["D_first_block_on_own_check"]["se_set"] for r in rr])
        cf = [r["clean_fraction_first_block_on_own_check"]["value"] - r["clean_fraction_of_blocks_2_on"]["value"] for r in rr]
        rule[c] = {"qubits": rr, "largest_shift": float(np.abs(d).max()), "largest_shift_over_se_of_D": float(z.max()), "mean_shift": float(d.mean()),
                   "largest_shift_over_its_own_se": float(max(abs(r["D_difference"]["value"]) / r["D_difference"]["se_set"] for r in rr)),
                   "clean_fraction_change_range": [min(cf), max(cf)]}
    rep["carry_over_between_shots"] = {"note": "order of executions: parameter sets first, shot index second; repetition delay 250 us", "conditions": carry}
    rep["first_block_rule"] = rule
    return rep


# ---------------------------------------------------------------- main

def _run(task):
    kind, arg = task
    t = time.time()
    fn = {"cond": job_condition, "eig": job_eig, "scenario": job_scenario, "coverage": job_coverage, "carry": job_carry}[kind]
    out = fn(arg)
    print(f"[{kind} {arg} {time.time() - t:.0f} s]", file=sys.stderr, flush=True)
    return out


def rounded(x):
    if isinstance(x, dict):
        return {str(k): rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.5g}") if math.isfinite(x) else None
    return x


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output")
    ap.add_argument("--selftest-only", action="store_true")
    ap.add_argument("--data-only", action="store_true", help="skip the self-tests (no output file is written)")
    ap.add_argument("--processes", type=int, default=3)
    args = ap.parse_args()
    tests = [("coverage", "plain"), ("coverage", "jitter")] + [("scenario", s) for s in SCENARIOS] + [("carry", None)]
    data = [("eig", "E0")] + [("cond", (c, q)) for c in CONDITIONS for q in range(6)] + [("eig", "E0R")]
    tasks = ([] if args.data_only else tests) + ([] if args.selftest_only else data)
    with mp.get_context("fork").Pool(max(1, min(3, args.processes))) as pool:
        got = pool.map(_run, tasks, chunksize=1)
    res = {}
    for (k, a), o in zip(tasks, got):
        if k == "cond":
            res.setdefault(a[0], []).append(o)
        else:
            res[{"coverage": f"coverage_{a}", "carry": "carry"}.get(k, a)] = o
    out = {"script": "analysis/cloud_run_leak_onset.py", "status": STATUS + "; not pre-registered"}
    ok = True
    if not args.data_only:
        out["selftest"] = selftest_report(res)
        ok = out["selftest"]["passed"]
    if not args.selftest_only:
        out["data"] = data_report(res)
        bad = [f"{c}/{r['qubit']}" for c, v in out["data"]["conditions"].items() for r in v["qubits"] if r["matches_report_json"] is not True]
        if bad:
            print("raw fraction differs from report.json:", bad)
            ok = False
    text = json.dumps(rounded(out), indent=1) + "\n"
    if args.output and not args.data_only:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text)
    elif args.data_only:
        print(text)
    print("self-tests and checks:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
