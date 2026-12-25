#!/usr/bin/env python3
"""Rechecks of the main-run statistics for the paper revision (exploratory).

Every data result here was chosen after seeing the data. Nothing is
pre-registered. Outcomes are x = +1 for "0" and x = -1 for "1"; a covariance
is dimensionless. Records are those of 15 October and 19 November 2026.

Sections of the output:
  1 lag_spectrum        lags 1 to 8 per qubit and pooled (A0, A1, A2); the fall
                        from lags 2-3 to lags 7-8, also with the first record
                        of the pair held to the same range at every lag (the
                        plateau grows along the shot and long lags leave out
                        its end, which alone makes the spectrum fall); growth
                        of the plateau along the shot
  2 cross_qubit         covariances between qubits at equal record and at lag 1
                        in both orders, centered per set and record, with the
                        largest |z|, chi-squares and the chance expectation
  3 flip_failures       "1,1" and "0,0" failures at the flip steps of B0, plain
                        and after one or three preceding "0", and clustering
                        after five equal outcomes
  4 long_runs           shots with ten equal outcomes in a row against the exact
                        expectation over all within-shot orders
  5 plateau_rank        mean covariance at lags 2 to 8 per qubit, in rank order
  6 lag1_excess         lag-1 covariance above the observed plateau
  7 amplitude           pulse amplitude error with the readout contrast taken
                        from the phase check C2 or from B0, at most 1
  8 last_record         mean of the last record against earlier records of the
                        same step type
  9 pair_position       clean pairs whose second readout is verified by the two
                        flips against pairs whose second readout is not

Item 9. In a clean block the records x0 x1 x2 x3 follow balanced steps and the
two flips after x3 read -x3 and x3. Let a readout repeat its previous report
with probability m whatever the state. After a balanced step the state agrees
with the previous report half of the time, so the report repeats with
probability (1 + m)/2 and the pairs (x0,x1) and (x1,x2) have covariance m. The
excess consists of m/2 wrong reports that repeat and m/2 missing right reports
that differ. A wrong x3 fails the two-flip check, so on (x2,x3) only the second
half survives: P(repeat) = 1/(2 - m) and the covariance is m/(2 - m), or m/2 to
first order. The mean over the three pairs is D = 5m/6 and unverified minus
verified is m/2 = 0.6 D. A covariance already present in the qubit's state
before the readout is confirmed by the flips, and the difference is zero. The
slope of the difference on 0.6 D is therefore 1 for a report memory and 0 for
an error of the step. It is also 0 for a readout that moves the state along
with its biased report, so slope 0 locates the covariance in the state that the
flips see and leaves its mechanism open.

Errors are delete-one-set jackknife errors: a parameter set (400 shots with one
draw of the phases) is the independent unit. The amplitude check has no sets;
its errors are the half-width of chi^2 <= minimum + 1.

  python analysis/cloud_run_main_recheck.py --output analysis/cloud_run_main_recheck.json
  python analysis/cloud_run_main_recheck.py --selftest-only

The self-tests use exact Markov kernels and sampled chains with known truth.
Exits nonzero if a self-test fails or if numbers saved in report.json and
diagnostics_exploratory.json do not come out again. Needs NumPy. Reads
data/cloudrun/ only; contacts no provider.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from statistics import NormalDist

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), "data", "cloudrun")
STATUS = "exploratory, chosen after seeing the data"
MAIN, FOLLOW = "2026-10-15_main", "2026-10-15_followup"
MINI, RERUN = "2026-10-15_fezmini", "2026-10-15_fezrepeat_rerun"
EIG, EIGR = "2026-11-19_eig", "2026-11-19_eigrepeat"
# name -> run directory, file, period in records of one step type
CONDITIONS = {"A0": (MAIN, "A0", 2), "A1": (MAIN, "A1", 2), "A2": (MAIN, "A2", 2),
              "T0": (FOLLOW, "T0", 6), "T1": (FOLLOW, "T1", 6), "F0": (MINI, "F0", 6),
              "G0": (RERUN, "G0", 6), "E0": (EIG, "E0", 8), "E0R": (EIGR, "E0", 8)}
PAIR_POSITION = ("T0", "T1", "G0", "E0", "E0R")
MAX_LAG = 8
RUN_LENGTH = 10
FLIP_WINDOW = 0.15
EARLIER = 5          # earlier records of the same step type the last record is compared with
D_SELECT = 5.0       # standard errors of D that put a qubit in the selected slope fits
Z_TEST = 4.5         # self-test tolerance in standard errors (fixed seeds)
SGN = np.repeat([1.0, -1.0], 3)


# ---------------------------------------------------------------- helpers

def rnd(v, n: int = 6):
    """Round nested values for a stable JSON; no negative zeros."""
    if isinstance(v, dict):
        return {str(k): rnd(x, n) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [rnd(x, n) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), n) + 0.0
    if isinstance(v, np.integer):
        return int(v)
    return v


def jackknife(stat, *tables):
    """stat maps set-summed tables (any leading axes) to (..., n). Value and set-level error."""
    tot = [t.sum(0) for t in tables]
    S = len(tables[0])
    J = stat(*[a - t for a, t in zip(tot, tables)])
    return stat(*tot), np.sqrt((S - 1) / S * ((J - J.mean(0)) ** 2).sum(0))


def jackknife_of_means(stat, table):
    """As jackknife, for a statistic of the mean over sets of one table."""
    S, tot = len(table), table.sum(0)
    J = stat((tot - table) / (S - 1))
    return stat(tot / S), np.sqrt((S - 1) / S * ((J - J.mean(0)) ** 2).sum(0))


def mean_se(a):
    """Mean over sets and its error (identical to the delete-one-set jackknife)."""
    return a.mean(0), a.std(0, ddof=1) / math.sqrt(len(a))


def pair(v, s, n: int = 6):
    return [rnd(float(v), n), rnd(float(s), n)]


def pairs(v, s, n: int = 6):
    return [pair(a, b, n) for a, b in zip(np.ravel(v), np.ravel(s))]


def chi2_sf(x: float, k: int) -> float:
    """P(chi-square with k degrees of freedom > x), by the finite recursion in k."""
    h = 0.5 * x
    if k % 2:
        q, term, a = math.erfc(math.sqrt(h)), math.sqrt(h / math.pi) * 2.0 * math.exp(-h), 1.5
        for _ in range((k - 1) // 2):
            q, term, a = q + term, term * h / a, a + 1.0
        return q
    q, term = 0.0, math.exp(-h)
    for i in range(k // 2):
        q, term = q + term, term * h / (i + 1)
    return q


def chance_max(zmax: float, n: int) -> dict:
    """Largest |z| of n independent standard normals: mean, median, chance of reaching zmax."""
    nd = NormalDist()
    grid = np.arange(0.0, 8.0, 0.002) + 0.001
    cdf = np.array([2.0 * nd.cdf(g) - 1.0 for g in grid])
    return {"statistics": n, "expected_max_abs_z": rnd(float((1.0 - cdf ** n).sum() * 0.002), 2),
            "median_max_abs_z": rnd(nd.inv_cdf(0.5 * (1.0 + 0.5 ** (1.0 / n))), 2),
            "probability_of_reaching_observed": rnd(1.0 - (2.0 * nd.cdf(zmax) - 1.0) ** n, 3)}


def load(name: str):
    run, fn, _ = CONDITIONS[name] if name in CONDITIONS else (MAIN, name, 0)
    with open(os.path.join(ROOT, run, "manifest.json"), encoding="utf-8") as fh:
        layout = json.load(fh)["build_report"]["layout"]
    with np.load(os.path.join(ROOT, run, fn + ".npz")) as z:
        r = z["r"]
        phi = z["phi"] if "phi" in z.files else z["beta"] - z["alpha"]
    return layout, r, phi


_LUT = np.array([bin(i).count("1") for i in range(1 << 16)], np.uint8)


def pack(r: np.ndarray) -> np.ndarray:
    """r (sets, shots, ..., K) of +-1 -> bits of (r = +1), (sets, ..., K, shots/16) uint16."""
    if r.shape[1] % 16:
        raise ValueError("shots per set must be a multiple of 16")
    return np.ascontiguousarray(np.moveaxis(np.packbits(r > 0, axis=1), 1, -1)).view(np.uint16)


def pop(a: np.ndarray) -> np.ndarray:
    return _LUT[a].sum(-1, dtype=np.int64)


# ---------------------------------------------------------------- items 1, 2, 5, 6

def second_moments(r: np.ndarray):
    """r (sets, shots, qubits, K) -> per-set means and covariances within a set and record.

    own[set, q, k, l] is the covariance of records k and k + l (l = 1 to 8, NaN past the
    end); cross0[set, a, b] and cross1[set, a, b] are the mean covariances of x_a(k) with
    x_b(k) and with x_b(k + 1). raw_* hold the products before centering."""
    S, N, Q, K = r.shape
    mean = np.empty((S, Q, K))
    own = np.full((S, Q, K, MAX_LAG), np.nan)
    c0, c1, raw0, raw1 = (np.empty((S, Q, Q)) for _ in range(4))
    rawlag = np.zeros((Q, MAX_LAG))
    for s in range(S):
        x = r[s].reshape(N, Q * K).astype(np.float32)
        P = (x.T @ x).astype(np.float64) / N                 # exact integers up to N before division
        m = x.sum(0, dtype=np.float64) / N
        mean[s] = m.reshape(Q, K)
        C = ((P - np.outer(m, m)) * N / (N - 1)).reshape(Q, K, Q, K)
        P = P.reshape(Q, K, Q, K)
        c0[s], raw0[s] = (np.einsum("akbk->ab", a) / K for a in (C, P))
        c1[s], raw1[s] = (np.einsum("akbk->ab", a[:, :-1, :, 1:]) / (K - 1) for a in (C, P))
        for lag in range(1, MAX_LAG + 1):
            i = np.arange(K - lag)
            for q in range(Q):
                own[s, q, :K - lag, lag - 1] = C[q, i, q, i + lag]
                rawlag[q, lag - 1] += P[q, i, q, i + lag].mean() / S
    return {"mean": mean, "own": own, "cross0": c0, "cross1": c1, "raw0": raw0, "raw1": raw1, "rawlag": rawlag}


def paper_lags(mo) -> np.ndarray:
    """The lag spectrum of report.json: one mean over all sets and records."""
    m = mo["mean"].mean(0)
    K = m.shape[1]
    return np.array([[mo["rawlag"][q, l - 1] - m[q, :K - l].mean() * m[q, l:].mean()
                      for l in range(1, MAX_LAG + 1)] for q in range(len(m))])


def with_pool(a: np.ndarray) -> np.ndarray:
    """(sets, qubits, ...) -> the same with the qubit mean appended as a last qubit."""
    return np.concatenate([a, a.mean(1, keepdims=True)], 1)


def window_plateau(own: np.ndarray, width: int, lags) -> np.ndarray:
    """Mean covariance at the given lags with both records inside each window of `width` records."""
    K = own.shape[2]
    out = []
    for w in range(K // width):
        out.append(np.mean([own[:, :, w * width:(w + 1) * width - l, l - 1].mean(2) for l in lags], 0))
    return np.stack(out, -1)


def lag_section(own: np.ndarray, layout) -> dict:
    K = own.shape[2]
    names = [str(p) for p in layout] + ["pooled"]
    lag = with_pool(np.nanmean(own, 2))
    first = with_pool(own[:, :, :K - MAX_LAG].mean(2))       # same first record at every lag
    v, s = mean_se(lag)
    out = {"lags": {n: pairs(v[i], s[i]) for i, n in enumerate(names)}}

    def fall(t):
        a, b = t[..., 1:3].mean(-1), t[..., 6:8].mean(-1)
        return np.stack([a - b, (a - b) / a, a], -1)

    for key, t in (("fall_lags23_to_lags78", lag), ("fall_same_first_records", first)):
        v, s = jackknife_of_means(fall, t)
        out[key] = {n: {"fall": pair(v[i, 0], s[i, 0]), "fraction_of_lags23": pair(v[i, 1], s[i, 1], 3)}
                    for i, n in enumerate(names)}
    width, lags = (16, range(2, 9)) if K >= 64 else (8, range(2, 5))
    w = with_pool(window_plateau(own, width, lags))
    v, s = mean_se(w)
    ratio, rs = jackknife_of_means(lambda x: x[..., -1:] / x[..., :1], w)
    out["growth_along_shot"] = {
        "window_records": width, "lags": [lags[0], lags[-1]],
        "plateau_per_window": {n: pairs(v[i], s[i]) for i, n in enumerate(names)},
        "last_minus_first_window": {n: pair(*mean_se(w[:, i, -1] - w[:, i, 0])) for i, n in enumerate(names)},
        "last_over_first_window": {n: pair(ratio[i, 0], rs[i, 0], 2) for i, n in enumerate(names)
                                   if v[i, 0] > 2.0 * s[i, 0]}}
    return out


def decay_time(fall, period_us: float) -> dict:
    """Decay time of a plateau proportional to exp(-lag x period / time), from the fraction lost over five lags."""
    f, s = fall["fraction_of_lags23"]
    t = [-5.0 * period_us / math.log(1.0 - x) if 0.0 < x < 1.0 else None for x in (f, f + s, f - s)]
    return {"record_period_us": rnd(period_us, 3), "value_us": rnd(t[0], 0) if t[0] else None,
            "at_fraction_plus_1se_us": rnd(t[1], 0) if t[1] else None,
            "at_fraction_minus_1se_us": rnd(t[2], 0) if t[2] else None}


def rank_section(own: np.ndarray, layout) -> dict:
    p = np.nanmean(own, 2)[..., 1:].mean(-1)
    v, s = mean_se(p)
    order = np.argsort(-v)
    return {"order": [{"qubit": int(layout[i]), "mean_lags_2_to_8": pair(v[i], s[i])} for i in order],
            "neighbor_differences": [
                {"qubits": [int(layout[a]), int(layout[b])], "difference": pair(*mean_se(p[:, a] - p[:, b]))}
                for a, b in zip(order[:-1], order[1:])]}


def excess_section(own: np.ndarray, layout) -> dict:
    """Lag 1 above the mean of lags 2 to 4, and above their straight line continued to lag 1."""
    lag = np.nanmean(own, 2)
    K = own.shape[2]
    parts = {"plateau_mean_lags_2_to_4": lag[..., 1:4].mean(-1),
             "excess_over_mean": lag[..., 0] - lag[..., 1:4].mean(-1),
             "excess_over_line": lag[..., 0] - lag[..., 1:4] @ np.array([4.0, 1.0, -2.0]) / 3.0,
             "lag1_without_last_record_minus_with": own[:, :, :K - 2, 0].mean(2) - lag[..., 0]}
    out = {}
    for i, p in enumerate(layout):
        out[str(p)] = {k: pair(*mean_se(a[:, i])) for k, a in parts.items()}
    out["pooled"] = {k: pair(*mean_se(a.mean(1))) for k, a in parts.items()}
    return out


def cross_entries(mo, layout) -> list:
    """(kind, a, b, value, se, one mean per record, one mean) with b read at the later record.

    The value is centered within each set and record. The last two entries subtract instead
    one mean per record over all sets, and one mean over all sets and records as in
    cloud_run_analyze.cross_qubit()."""
    Q, K = mo["mean"].shape[1:]
    g = mo["mean"].mean(0)
    v0, s0 = mean_se(mo["cross0"])
    v1, s1 = mean_se(mo["cross1"])
    w0 = mo["raw0"].mean(0) - g @ g.T / K
    w1 = mo["raw1"].mean(0) - g[:, :-1] @ g[:, 1:].T / (K - 1)
    u0 = mo["raw0"].mean(0) - np.outer(g.mean(1), g.mean(1))
    u1 = mo["raw1"].mean(0) - np.outer(g[:, :-1].mean(1), g[:, 1:].mean(1))
    out = []
    for a in range(Q):
        for b in range(Q):
            if a < b:
                out.append(("equal_record", layout[a], layout[b], v0[a, b], s0[a, b], w0[a, b], u0[a, b]))
            if a != b:
                kind = "lag1_listed_first_leads" if a < b else "lag1_listed_second_leads"
                out.append((kind, layout[a], layout[b], v1[a, b], s1[a, b], w1[a, b], u1[a, b]))
    return out


def cross_section(entries: dict) -> dict:
    """entries: condition -> cross_entries()."""
    kinds = ("equal_record", "lag1_listed_first_leads", "lag1_listed_second_leads")
    out, every = {"conditions": {}}, []
    for c, rows in entries.items():
        z = {k: [(e[3] / e[4], e) for e in rows if e[0] == k] for k in kinds}
        every += [(t, c, e) for k in kinds for t, e in z[k]]
        out["conditions"][c] = {k: {
            "max_abs_z": rnd(max(abs(t) for t, _ in z[k]), 2),
            "chi2": rnd(sum(t * t for t, _ in z[k]), 1), "dof": len(z[k]),
            "p": rnd(chi2_sf(sum(t * t for t, _ in z[k]), len(z[k])), 3),
            "values": [[e[1], e[2], rnd(e[3]), rnd(e[4])] for _, e in z[k]]} for k in kinds}
    top = sorted(every, key=lambda t: -abs(t[0]))
    chi2 = sum(t[0] ** 2 for t in every)
    first = [t for t in every if t[2][0] != kinds[2]]
    out["largest"] = [{"condition": c, "kind": e[0], "leads": e[1], "follows": e[2], "z": rnd(t, 2),
                       "covariance": pair(e[3], e[4])} for t, c, e in top[:3]]
    out["all"] = {"max_abs_z": rnd(abs(top[0][0]), 2), **chance_max(abs(top[0][0]), len(every)),
                  "chi2": rnd(chi2, 1), "p": rnd(chi2_sf(chi2, len(every)), 3)}
    out["one_order_only"] = {"max_abs_z": rnd(max(abs(t[0]) for t in first), 2), "statistics": len(first)}
    for i, k in ((5, "one_mean_per_record"), (6, "one_mean_over_all_records")):
        out["max_abs_z_with_" + k] = rnd(max(abs(e[i] / e[4]) for _, _, e in every), 2)
    return out


# ---------------------------------------------------------------- item 3

FLIP_RATES = ("fail_11", "fail_11_after_one_0", "fail_11_after_three_0", "fail_11_after_five_1",
              "fail_00", "fail_00_after_one_0", "fail_00_after_three_0", "fail_00_after_five_0",
              "joint_11_all_records", "joint_00_all_records")
FLIP_KEYS = FLIP_RATES + ("excess", "excess_after_one_0", "excess_after_three_0", "share_after_one_0",
                          "share_after_three_0")


def flip_counts(r: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """r (sets, shots, K), phi (sets, K) -> counts [set, rate, (failures, trials)].

    A flip step is an odd record with |phi| < 0.15, as in cloud_run_diagnostics.py. The
    conditional rates use records k >= 5 only, so that each has five earlier records and
    all compare the same steps; the two joint rates use every flip step."""
    S, N, K = r.shape
    out = np.zeros((S, len(FLIP_RATES), 2))
    d = np.abs((phi + math.pi) % (2.0 * math.pi) - math.pi)
    for k in range(1, K, 2):
        sel = np.nonzero(d[:, k] < FLIP_WINDOW)[0]
        if not len(sel):
            continue
        one = r[sel, :, max(k - 5, 0):k + 1] < 0             # [..., -1] is the flip step
        p, f = one[..., -2], one[..., -1]
        out[sel, 8] += np.stack([(p & f).sum(1), np.full(len(sel), N)], 1)
        out[sel, 9] += np.stack([(~p & ~f).sum(1), np.full(len(sel), N)], 1)
        if k < 5:
            continue
        z1 = ~one[..., -3]
        z3 = z1 & ~one[..., -4] & ~one[..., -5]
        masks = [p, p & z1, p & z3, one[..., :5].all(-1), ~p, ~p & z1, ~p & z3, ~one[..., :5].any(-1)]
        for i, m in enumerate(masks):
            out[sel, i] += np.stack([(m & (f if i < 4 else ~f)).sum(1), m.sum(1)], 1)
    return out


def flip_stat(t):
    """Counts [..., rate, 2] -> FLIP_KEYS."""
    f = t[..., 0] / t[..., 1]
    e = f[..., 0:3] - f[..., 4:7]                            # plain, after one "0", after three "0"
    return np.concatenate([f, e, e[..., 1:] / e[..., :1]], -1)


def flip_section(tables, layout, leak) -> dict:
    """leak: physical qubit -> (g0, g1), the paper's leak-in probabilities per readout."""
    out = {}
    for q, t in zip(layout, tables):
        v, s = jackknife(flip_stat, t)
        e = {k: pair(a, b, 5) for k, a, b in zip(FLIP_KEYS, v, s)}
        e["trials_after_five_1"], e["trials_after_five_0"] = int(t[:, 3, 1].sum()), int(t[:, 7, 1].sum())
        e["ratio_joint_11_over_00"] = rnd(v[8] / v[9], 3)
        if leak:
            # A leak that starts in the readout before the flip, or in the flip's own readout from |0>,
            # gives "1,1" after any history: at most g0 + g1 and g0 (a leaked qubit always reads "1").
            b = 2.0 * leak[q][0] + leak[q][1]
            e["fresh_leak_upper_bound"] = rnd(b, 5)
            e["share_after_three_0_minus_fresh_leaks"] = rnd((v[12] - b) / v[10], 3)
        out[str(q)] = e
    return out


# ---------------------------------------------------------------- item 4

def p_run(K: int, L: int) -> np.ndarray:
    """Chance that j ones in random order among K records hold a run of at least L, for j = 0 to K."""
    out = np.zeros(K + 1)
    for j in range(K + 1):
        z = K - j                                            # ones fall into z + 1 gaps, each at most L - 1
        none = sum((-1) ** i * math.comb(z + 1, i) * math.comb(j - i * L + z, z)
                   for i in range(min(z + 1, j // L) + 1))
        out[j] = 1.0 - none / math.comb(K, j)
    return out


def has_run(m: np.ndarray, L: int) -> np.ndarray:
    """True where a row of the boolean m holds at least L in a row."""
    c = np.zeros(m.shape[:-1], np.int8)
    hit = np.zeros(m.shape[:-1], bool)
    for k in range(m.shape[-1]):
        c = (c + 1) * m[..., k]
        hit |= c >= L
    return hit


def run_table(r: np.ndarray, L: int = RUN_LENGTH) -> np.ndarray:
    """r (sets, shots, qubits, K) -> [set, qubit, (ones, zeros), (observed, expected)] fractions of shots."""
    pr = p_run(r.shape[-1], L)
    out = np.empty((r.shape[0], r.shape[2], 2, 2))
    for q in range(r.shape[2]):
        for i in (0, 1):
            m = (r[:, :, q] < 0) if i == 0 else (r[:, :, q] > 0)
            out[:, q, i, 0] = has_run(m, L).mean(1)
            out[:, q, i, 1] = pr[m.sum(-1)].mean(1)
    return out


def run_section(t: np.ndarray, layout) -> dict:
    t = with_pool(t)
    v, _ = mean_se(t)
    d, ds = mean_se(t[..., 0] - t[..., 1])
    return {n: {k: {"observed": rnd(v[q, i, 0]), "expected": rnd(v[q, i, 1]), "excess": pair(d[q, i], ds[q, i])}
                for i, k in enumerate(("ones", "zeros"))}
            for q, n in enumerate([str(p) for p in layout] + ["pooled"])}


# ---------------------------------------------------------------- item 7

def amplitude_profile(m, y, shots: int, c0: float | None = None, sc: float = 0.0, floor: float = 0.5,
                      ceiling: float = 1.0) -> dict:
    """mean outcome = b - c sin(m pi eps / 2) after m sx pulses, m = 1 (mod 4).

    The contrast c lies in [floor, ceiling]. With c0 it also carries the measured value
    c0 +- sc, first cut to the allowed range. chi^2 is profiled over eps on a grid; b and c
    follow by weighted least squares. The covariance term is A = c^2 sin^2(pi eps / 2)."""
    m, y = np.asarray(m, float), np.asarray(y, float)
    w = shots / np.clip(1.0 - y ** 2, 1e-6, None)
    grid = np.arange(-4000, 4001) * 5e-6
    T = np.sin(np.outer(grid, m) * math.pi / 2.0)
    sw, sy, s1, ss, st = w.sum(), (w * y).sum(), T @ w, T ** 2 @ w, T @ (w * y)
    prior = 0.0 if c0 is None else sc ** -2
    c0 = 1.0 if c0 is None else min(max(c0, floor), ceiling)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = (prior * c0 - (st - s1 * sy / sw)) / (prior + ss - s1 ** 2 / sw)
    c = np.clip(np.where(np.isfinite(c), c, c0), floor, ceiling)
    b = (sy + c * s1) / sw
    fit = (w * (y - b[:, None] + c[:, None] * T) ** 2).sum(1)
    chi2 = fit + prior * (c - c0) ** 2
    i = int(chi2.argmin())
    A = c ** 2 * np.sin(math.pi * grid / 2.0) ** 2
    band = chi2 <= chi2[i] + 1.0
    return {"eps_percent": pair(100 * grid[i], 50 * (grid[band].max() - grid[band].min()), 3),
            "contrast": rnd(float(c[i]), 4), "A": pair(A[i], 0.5 * (A[band].max() - A[band].min()), 7),
            "chi2": rnd(float(fit[i]), 1)}


def cosine_amplitude(y, phi, shots: int):
    """Weighted fit y = a - c cos(phi) + s sin(phi); returns c and its error."""
    X = np.stack([np.ones_like(phi), -np.cos(phi), np.sin(phi)], 1)
    mu = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    w = shots / np.clip(1.0 - mu ** 2, 0.02, None)
    C = np.linalg.inv(X.T @ (w[:, None] * X))
    c = C @ (X.T @ (w * y))
    chi2 = float((w * (y - X @ c) ** 2).sum())
    return float(c[1]), math.sqrt(C[1, 1] * max(1.0, chi2 / (len(y) - 3)))


def b0_products(r: np.ndarray, phi: np.ndarray):
    """Mean of x_(k-1) x_k over the shots of a set at the probe steps k, with the step angle."""
    y = (r[:, :, 0:-1:2].astype(np.int8) * r[:, :, 1::2]).mean(1)
    return y.ravel(), phi[:, 1::2].ravel()


def amplitude_section(b0_contrast) -> dict:
    """b0_contrast: contrast and error per qubit of the main run, from the B0 records."""
    out, largest = {}, []
    for label, run in (("main", MAIN), ("T0", FOLLOW), ("F0", MINI)):
        with np.load(os.path.join(ROOT, run, "amplitude.npz")) as z:
            m, r = z["m"], z["r"]
        with open(os.path.join(ROOT, run, "manifest.json"), encoding="utf-8") as fh:
            layout = json.load(fh)["build_report"]["layout"]
        y, shots = r.astype(float).mean(1), r.shape[1]
        c2 = None
        if os.path.exists(os.path.join(ROOT, run, "C2.npz")):
            with np.load(os.path.join(ROOT, run, "C2.npz")) as z:
                c2 = (z["r"][..., 0].astype(float).mean(1), z["phi"][..., 0], z["r"].shape[1])
        if label == "F0":
            _, rf, _ = load("F0")
            flips = (rf[..., 3::6] * rf[..., 4::6]).mean((0, 1, 3))   # B4 to F1: minus contrast x retention
        out[label] = {}
        for q, p in enumerate(layout):
            e = {"free_contrast_at_most_1": amplitude_profile(m, y[:, q], shots)}
            if c2 is not None:
                c, s = cosine_amplitude(c2[0][:, q], c2[1][:, q], c2[2])
                e["C2_contrast"] = pair(c, s, 4)
                e["with_C2_contrast"] = amplitude_profile(m, y[:, q], shots, c, s)
                main = e["with_C2_contrast"]
            else:
                e["flip_step_contrast_lower_bound"] = rnd(-float(flips[q]), 4)
                e["with_flip_step_bound"] = amplitude_profile(m, y[:, q], shots, floor=min(-float(flips[q]), 1.0))
                main = e["with_flip_step_bound"]
            if label == "main":
                e["B0_contrast"] = pair(*b0_contrast[q], 4)
                e["with_B0_contrast"] = amplitude_profile(m, y[:, q], shots, *b0_contrast[q])
            out[label][str(p)] = e
            largest.append((main["A"], main["eps_percent"], label, p))
    top = max(largest, key=lambda t: t[0][0])
    out["largest_A"] = {"run": top[2], "qubit": top[3], "A": top[0]}
    top = max(largest, key=lambda t: abs(t[1][0]))
    out["largest_abs_eps"] = {"run": top[2], "qubit": top[3], "eps_percent": top[1]}
    return out


# ---------------------------------------------------------------- item 8

def last_record_section(mean: np.ndarray, layout, period: int) -> dict:
    """mean (sets, qubits, K): last record minus the five earlier records of its step type.

    control repeats this for the previous record of the same type and the four before it. A
    trend along the shot, such as growing leakage, enters both; offset minus control does not
    hold a steady trend beyond half a period."""
    K = mean.shape[-1]
    ks = [K - 1 - period * i for i in range(EARLIER + 1)]
    d = mean[..., ks[0]] - mean[..., ks[1:]].mean(-1)
    c = mean[..., ks[1]] - mean[..., ks[2:]].mean(-1)
    (v, s), (cv, cs), (ev, es) = mean_se(d), mean_se(c), mean_se(d - c)
    return {"qubits": {str(p): {"offset": pair(v[i], s[i], 5), "z": rnd(v[i] / s[i], 1),
                                "control": pair(cv[i], cs[i], 5),
                                "offset_minus_control": pair(ev[i], es[i], 5)} for i, p in enumerate(layout)},
            "chi2": rnd(float(((v / s) ** 2).sum()), 1), "control_chi2": rnd(float(((cv / cs) ** 2).sum()), 1),
            "dof": len(layout)}


# ---------------------------------------------------------------- item 9

POSITION_NAMES = ("pair_x0x1", "pair_x1x2", "pair_x2x3_verified", "D", "unverified_minus_verified")


def position_tables(X: np.ndarray, phi: np.ndarray, B: int, first_block: bool = False) -> np.ndarray:
    """Counts [set, pair, relabel class, previous (+,-), next (+,-)] on clean blocks of one qubit.

    X (sets, K, words) holds the bits of x = +1. A block is clean when its own check and
    that of the block before are normal; the first block of a shot has no check before it
    and enters only with first_block."""
    S, K, W = X.shape
    b = X.reshape(S, K // B, B, W)
    cls = (np.sin(phi) > 0).reshape(S, K // B, B)
    ok = (b[:, :, 4] ^ b[:, :, 3]) & ~(b[:, :, 5] ^ b[:, :, 3])
    prev = np.concatenate([np.full_like(ok[:, :1], 0xFFFF), ok[:, :-1]], 1)
    use = slice(0 if first_block else 1, None)
    m = (ok & prev)[:, use]
    out = np.empty((S, 3, 2, 2, 2))
    for j in (1, 2, 3):
        x, y, c = b[:, use, j - 1], b[:, use, j], cls[:, use, j]
        n, nx, ny, nxy = pop(m), pop(m & x), pop(m & y), pop(m & x & y)
        t = np.stack([nxy, nx - nxy, ny - nxy, n - nx - ny + nxy], -1).reshape(n.shape + (2, 2))
        out[:, j - 1, 0] = (t * c[..., None, None]).sum(1)
        out[:, j - 1, 1] = (t * ~c[..., None, None]).sum(1)
    return out


def position_stat(t):
    """Counts [..., pair, class, previous, next] -> POSITION_NAMES.

    The covariance of a pair is half the difference of E[next | previous], averaged over
    the two relabel classes (the previous outcome is balanced, so both definitions agree)."""
    e = (t[..., 0] - t[..., 1]) / t.sum(-1)
    p = (0.5 * (e[..., 0] - e[..., 1])).mean(-1)
    return np.concatenate([p, p.mean(-1, keepdims=True), 0.5 * (p[..., :1] + p[..., 1:2]) - p[..., 2:]], -1)


def slope_fit(rows, select: bool) -> dict:
    """Weighted slope through the origin of the difference on 0.6 D. rows: (label, value, error) of position_stat.

    The errors of D and of the difference are uncorrelated for equal errors of the three
    pairs. Noise in D adds to the sum of squares; its share is given and is small."""
    rows = [r for r in rows if not select or abs(r[1][3]) > D_SELECT * r[2][3]]
    if not rows:
        return {"qubits": []}
    x, y = (np.array([r[1][i] for r in rows]) for i in (3, 4))
    sx, sy = (np.array([r[2][i] for r in rows]) for i in (3, 4))
    x, sx, w = 0.6 * x, 0.6 * sx, sy ** -2
    sxx = float((w * x * x).sum())
    k, s = float((w * x * y).sum()) / sxx, sxx ** -0.5
    return {"qubits": [r[0] for r in rows], "slope": pair(k, s, 3),
            "standard_errors_below_1": rnd((1.0 - k) / s, 1),
            "chi2": rnd(float((w * (y - k * x) ** 2).sum()), 1), "dof": len(rows) - 1,
            "noise_share_of_x_squared": rnd(float((w * sx * sx).sum()) / sxx, 3)}


def position_section(tables: dict, layouts: dict) -> dict:
    """tables: (condition, first_block) -> list over qubits of position_tables()."""
    out, rows = {"per_qubit": {}}, {False: [], True: []}
    for (c, fb), ts in tables.items():
        for p, t in zip(layouts[c], ts):
            v, s = jackknife(position_stat, t)
            rows[fb].append((f"{c}/{p}", v, s))
            if not fb:
                out["per_qubit"].setdefault(c, {})[str(p)] = {
                    **{k: pair(a, b) for k, a, b in zip(POSITION_NAMES, v, s)},
                    "expected_if_report_memory": rnd(0.6 * v[3])}
    groups = {"E0": ("E0",), "E0_E0R": ("E0", "E0R"), "ibm_fez_E0_E0R_G0": ("E0", "E0R", "G0"),
              "ibm_kingston_T0_T1": ("T0", "T1"), "all": PAIR_POSITION}
    out["slopes"] = {}
    for g, cs in groups.items():
        for label, fb, sel in (("D_beyond_5se", False, True), ("all_qubits", False, False),
                               ("D_beyond_5se_first_block_included", True, True)):
            out["slopes"].setdefault(g, {})[label] = slope_fit(
                [r for r in rows[fb] if r[0].split("/")[0] in cs], sel)
    return out


# ---------------------------------------------------------------- exact kernels and sampled chains

MODEL = dict(step=0.0, delta=0.0, repeat=0.0, follow=0.0, m0=0.0, m1=0.0, e0=0.0, e1=0.0, t_before=0.0,
             t_after=0.0, g0=0.0, g1=0.0, gdn=0.0, q2=1.0)


def kernel(model: dict, phi) -> np.ndarray:
    """One step and readout: [..., 3 s + l, 3 r + l'], s and r report index (0 for +1), l level.

    A leaked level returns to |1> (gdn) and |1> decays (t_before); the pulses give
    <Z> = -b cos(phi + delta) + b step sin^2(phi); then leak-in (g0, g1) and the report:
    misreads e0, e1 with m0, m1 added after a reported "1", a leaked level reports "1" with
    probability q2; with probability |repeat| the report instead copies (or, for a negative
    value, inverts) the previous one; with probability |follow| it does so and the state
    moves to the reported level. Last, |1> decays (t_after)."""
    m = {**MODEL, **model}
    phi = np.asarray(phi, float)
    pre = np.array([[1, 0, 0], [m["t_before"], 1 - m["t_before"], 0], [0, m["gdn"], 1 - m["gdn"]]])
    z = -np.cos(phi + m["delta"]) + m["step"] * np.sin(phi) ** 2
    U = np.zeros(phi.shape + (3, 3))
    U[..., 0, 0] = U[..., 1, 1] = 0.5 * (1 + z)
    U[..., 0, 1] = U[..., 1, 0] = 0.5 * (1 - z)
    U[..., 2, 2] = 1.0
    leak = np.array([[1 - m["g0"], 0, m["g0"]], [0, 1 - m["g1"], m["g1"]], [0, 0, 1]])
    late = np.array([[1, 0, 0], [m["t_after"], 1 - m["t_after"], 0], [0, 0, 1]])
    A = pre @ U @ leak
    K = np.empty(phi.shape + (6, 6))
    for s in (0, 1):
        one = np.array([m["e0"] + m["m0"] * s, 1 - m["e1"] - m["m1"] * s, m["q2"]])
        c = s if m["repeat"] >= 0 else 1 - s
        one = (1 - abs(m["repeat"])) * one + abs(m["repeat"]) * c
        f, fa = (s if m["follow"] >= 0 else 1 - s), abs(m["follow"])
        for r in (0, 1):
            R = np.diag((1 - fa * np.array([1, 1, 0])) * (one if r else 1 - one))
            if r == f:
                R[0, r] += fa
                R[1, r] += fa
            K[..., 3 * s:3 * s + 3, 3 * r:3 * r + 3] = A @ R @ late
    return K


BALANCED = np.array([0.5, 1.5]) * math.pi


def exact_covariances(model: dict, K: int) -> np.ndarray:
    """cov(x_k, x_(k+l)) of a balanced chain started in |0>, [k, l - 1], NaN past the end."""
    G = kernel(model, BALANCED).mean(0)
    v = [np.eye(6)[0] @ G]
    for _ in range(K - 1):
        v.append(v[-1] @ G)
    out = np.full((K, MAX_LAG), np.nan)
    for k in range(K):
        a = v[k] * SGN
        for lag in range(1, MAX_LAG + 1):
            a = a @ G
            if k + lag < K:
                out[k, lag - 1] = a @ SGN - (v[k] @ SGN) * (v[k + lag] @ SGN)
    return out


def exact_positions(model: dict, B: int = 6, blocks: int = 8) -> np.ndarray:
    """POSITION_NAMES for clean blocks, by summing over the reports of a block."""
    Gb, Gf, Gr = (kernel(model, a).mean(0) for a in (BALANCED, np.zeros(1), np.full(1, math.pi)))
    keep = [np.diag(np.repeat([1.0, 0.0], 3)), np.diag(np.repeat([0.0, 1.0], 3))]
    v = np.eye(6)[0]
    for _ in range(blocks):
        t, end = np.zeros((3, 2, 2)), np.zeros(6)
        for code in range(16):
            x = [(code >> i) & 1 for i in range(4)]
            u = v
            for a in x:
                u = u @ Gb @ keep[a]
            u = u @ Gf @ keep[1 - x[3]] @ Gf @ keep[x[3]]
            for j in range(3):
                t[j, x[j], x[j + 1]] += u.sum()
            end += u
        v = end / end.sum()
        if B == 8:
            v = v @ Gr @ Gf
    return position_stat(np.repeat(t[:, None], 2, 1))


def exact_flip_rates(model: dict, K: int, mean_cos: float) -> np.ndarray:
    """FLIP_KEYS of a chain whose even records are balanced and whose odd records are probes.

    The kernel is linear in cos(phi) when step = delta = 0, so a history with drawn probe
    angles needs only their mean cosine. Flip steps are taken at phi = 0."""
    Gb, Gf = kernel(model, BALANCED).mean(0), kernel(model, np.zeros(1))[0]
    Gp = kernel(model, np.array([math.acos(mean_cos)]))[0]
    one, zero = np.diag(np.repeat([0.0, 1.0], 3)), np.diag(np.repeat([1.0, 0.0], 3))
    full = np.eye(6)
    hist = [[full] * 4 + [one], [full] * 3 + [zero, one], [full] + [zero] * 3 + [one], [one] * 5,
            [full] * 4 + [zero], [full] * 3 + [zero, zero], [full] + [zero] * 4, [zero] * 5]
    t = np.zeros((len(FLIP_RATES), 2))
    v = np.eye(6)[0]
    for k in range(K):                                       # v is the state before record k
        if k % 2 and k >= 1:                                 # joint rates at every flip step
            t[8] += [(v @ one @ Gf @ one).sum(), 1.0]
            t[9] += [(v @ zero @ Gf @ zero).sum(), 1.0]
        if k + 5 < K and k % 2 == 0:                         # history k ... k+4, flip at k+5
            for i, h in enumerate(hist):
                u = v
                for j, keep in enumerate(h):
                    u = u @ (Gb if (k + j) % 2 == 0 else Gp) @ keep
                t[i] += [(u @ Gf @ (one if i < 4 else zero)).sum(), u.sum()]
        v = v @ (Gb if k % 2 == 0 else Gp)
    return flip_stat(t)


def sample(model: dict, phi: np.ndarray, shots: int, rng) -> np.ndarray:
    """phi (sets, K) -> sampled reports (sets, shots, K) from |0> with a previous report "0"."""
    S, K = phi.shape
    cum = np.cumsum(kernel(model, phi), -1)                  # [set, k, from, to]
    state = np.zeros((S, shots), np.int64)
    out = np.empty((S, shots, K), np.int8)
    rows = np.arange(S)[:, None]
    for k in range(K):
        u = rng.random((S, shots, 1), dtype=np.float32)
        state = np.minimum((u > cum[rows, k, state]).sum(-1), 5)
        out[:, :, k] = np.where(state < 3, 1, -1)
    return out


def balanced_angles(S: int, K: int, rng) -> np.ndarray:
    return BALANCED[rng.integers(0, 2, (S, K))]


def tagged_angles(S: int, K: int, B: int, rng) -> np.ndarray:
    phi = balanced_angles(S, K, rng)
    k = np.arange(K) % B
    phi[:, k >= 4] = 0.0
    phi[:, k == 6] = math.pi
    return phi


# ---------------------------------------------------------------- self-tests

LEAKY = dict(e0=0.008, e1=0.005, g0=6e-4, g1=1.4e-3, gdn=0.03, q2=0.97)


def selftest(_=None) -> dict:
    checks = {}

    def add(name, passed, **info):
        checks[name] = {"pass": bool(passed), **rnd(info, 5)}

    def z_of(v, s, truth):
        return float(np.max(np.abs((np.asarray(v) - np.asarray(truth)) / np.asarray(s))))

    # exact statements
    ref = [(3.841459, 1, .05), (5.991465, 2, .05), (24.99579, 15, .05), (163.1161, 135, .05)]
    add("chi2_tail", all(abs(chi2_sf(x, k) - p) < 1e-5 for x, k, p in ref))
    K, L = 13, 4
    bits = (np.arange(1 << K)[:, None] >> np.arange(K)) & 1 == 1
    brute = np.bincount(bits.sum(1), has_run(bits, L), K + 1) / np.bincount(bits.sum(1), minlength=K + 1)
    add("run_chance_equals_enumeration", np.allclose(brute, p_run(K, L), atol=1e-12))
    n = 200000
    zs = np.abs(np.random.default_rng(1).standard_normal((n // 10, 135))).max(1)
    c = chance_max(3.0, 135)
    add("chance_of_largest_z", abs(zs.mean() - c["expected_max_abs_z"]) < 0.02
        and abs((zs >= 3).mean() - c["probability_of_reaching_observed"]) < 0.015, sampled_mean=zs.mean())

    # item 9, exact: slope of the difference on 0.6 D per mechanism
    S = lambda **kw: (lambda p: p[4] / (0.6 * p[3]))(exact_positions(kw))     # noqa: E731
    static = dict(e0=0.004, e1=0.008, t_before=0.004, t_after=0.006)
    exact = {"report_repeats": S(repeat=1e-3), "report_switches": S(repeat=-1e-3),
             "report_repeats_with_static_errors": S(repeat=1e-3, **static),
             "misread_of_0_depends_on_report": S(m0=1e-3, **static),
             "misread_of_1_depends_on_report": S(m1=-1e-3, **static),
             "step_error": S(step=1e-3), "step_error_with_static_errors": S(step=5e-3, **static),
             "state_follows_biased_report": S(follow=1e-3),
             "half_report_half_step": S(repeat=6e-4, step=5e-4)}
    want = [1, 1, 1, 1, 1, 0, 0, 0, 0.5]
    big = exact_positions(dict(repeat=0.06))
    add("pair_position_exact", all(abs(a - b) < 0.05 for a, b in zip(exact.values(), want))
        and abs(big[2] - 0.06 / 1.94) < 1e-9 and abs(big[0] - 0.06) < 1e-9, slopes=exact)

    # items 1, 5, 6: leakage with a step error of either sign, neither, and leakage alone, against exact covariances
    rng = np.random.default_rng(20261224)
    models = [dict(LEAKY, step=0.03), dict(LEAKY, step=-0.03, g0=2e-3, g1=2e-3), dict(LEAKY, g0=0.0, g1=0.0), LEAKY]
    K = 64
    r = np.stack([sample(m, balanced_angles(300, K, rng), 400, rng) for m in models], 2)
    truth = np.stack([exact_covariances(m, K) for m in models])
    mo = second_moments(r)
    v, s = mean_se(np.nanmean(mo["own"], 2))
    add("lag_spectrum", z_of(v, s, np.nanmean(truth, 1)) < Z_TEST, largest_z=z_of(v, s, np.nanmean(truth, 1)))
    direct = [[np.cov(r[:, :, q, :-l].astype(float).ravel(), r[:, :, q, l:].astype(float).ravel(), bias=True)[0, 1]
               for l in (1, 8)] for q in range(4)]
    add("paper_estimator", np.allclose(paper_lags(mo)[:, [0, 7]], direct, atol=1e-9))
    sec = lag_section(mo["own"], range(4))
    tl = np.nanmean(truth, 1)
    f = [sec["fall_lags23_to_lags78"][str(q)]["fall"] for q in (0, 1)]
    ft = tl[:2, 1:3].mean(1) - tl[:2, 6:8].mean(1)
    tw = window_plateau(truth[None], 16, range(2, 9))[0]
    g = [sec["growth_along_shot"]["last_over_first_window"][str(q)] for q in (0, 1)]
    zg = max(abs(a[0] - tw[q, -1] / tw[q, 0]) / a[1] for q, a in enumerate(g))
    zf = max(abs(a[0] - t) / a[1] for a, t in zip(f, ft))
    add("fall_and_growth", zf < Z_TEST and zg < Z_TEST and tw[0, -1] / tw[0, 0] > 1.5, z_fall=zf, z_growth=zg,
        true_growth=[tw[q, -1] / tw[q, 0] for q in (0, 1)])
    lk = exact_covariances(LEAKY, K)[:K - MAX_LAG]
    a, b = lk[:, 1:3].mean(), lk[:, 6:8].mean()
    tau = decay_time({"fraction_of_lags23": [1 - b / a, 0.0]}, 1.0)["value_us"]
    raw = np.nanmean(exact_covariances(LEAKY, K), 0)
    true, lost = -1 / math.log(1 - LEAKY["gdn"]), [1 - b / a, 1 - raw[6:8].mean() / raw[1:3].mean()]
    add("decay_time", abs(tau / true - 1) < 0.1 and lost[1] > lost[0], exact_records=tau, true_records=true,
        fraction_lost_same_first_and_all_records=lost)
    ex = excess_section(mo["own"], range(4))
    te = tl[:, 0] - tl[:, 1:4].mean(1)
    ze = max(abs(ex[str(q)]["excess_over_mean"][0] - te[q]) / ex[str(q)]["excess_over_mean"][1] for q in range(4))
    add("lag1_excess", ze < Z_TEST and abs(te[0] - 0.03) < 5e-3 and abs(te[1] + 0.03) < 5e-3, z=ze, exact_excess=te)
    order = [e["qubit"] for e in rank_section(mo["own"], range(4))["order"]]
    add("rank_order", order[0] == 1 and order[-1] == 2, order=order, exact=tl[:, 1:].mean(1))

    # item 4: leakage alone adds runs of "1" only, a memoryless chain has none of either, and a step
    # error of negative sign shortens the runs of "0"
    d, ds = mean_se(np.diff(run_table(r), axis=-1)[..., 0])
    zr = -d / ds
    add("long_runs", zr[3, 0] > 8 and abs(zr[3, 1]) < Z_TEST and np.abs(zr[2]).max() < Z_TEST
        and zr[1, 1] < -Z_TEST, z=zr)

    # item 2: covariance injected from the second-listed to the first-listed qubit at lag 1
    r = rng.choice(np.array([-1, 1], np.int8), (200, 400, 3, 64))
    hit = rng.random((200, 400, 63)) < 0.02
    r[:, :, 0, 1:] = np.where(hit, r[:, :, 2, :-1], r[:, :, 0, 1:])
    r[:, :, 1:, -1] = np.where(rng.random((200, 400, 2)) < 0.4, -1, r[:, :, 1:, -1])   # shifted last records
    e = {(x[0], x[1], x[2]): x for x in cross_entries(second_moments(r), [0, 1, 2])}
    hitz = e.pop(("lag1_listed_second_leads", 2, 0))
    other = max(abs(x[3] / x[4]) for x in e.values())
    shifted = e[("equal_record", 1, 2)]
    bias = 0.16 * 63 / 64 ** 2                               # two shifts of 0.4 in one record of 64
    add("cross_qubit_orders", abs(hitz[3] - 0.02) < Z_TEST * hitz[4] and other < 4
        and abs(shifted[6] - shifted[3] - bias) < 3e-4, injected=0.02, found=hitz[3], largest_other_z=other,
        bias_of_one_mean_over_records=[shifted[6] - shifted[3], bias])

    # item 8
    m = second_moments(r)["mean"]
    o = last_record_section(m, [0, 1, 2], 2)["qubits"]
    add("last_record", all(abs(o[str(q)]["offset"][0] + (0.4 if q else 0)) < Z_TEST * o[str(q)]["offset"][1]
                           and abs(o[str(q)]["control"][0]) < Z_TEST * o[str(q)]["control"][1] for q in range(3)),
        offsets=[o[str(q)]["offset"] for q in range(3)])

    # item 3: leakage alone, unequal static errors alone, and both
    S_, K = 400, 64
    zmax, share = 0.0, {}
    for name, model in (("leakage_only", dict(LEAKY, e0=0.006, e1=0.006, q2=0.98)),
                        ("static_only", dict(e0=0.012, e1=0.004, t_before=0.004)),
                        ("both", dict(LEAKY, t_before=0.004))):
        phi = balanced_angles(S_, K, rng)
        flip = rng.random((S_, K // 2)) < 0.3
        phi[:, 1::2] = np.where(flip, 0.0, rng.uniform(FLIP_WINDOW, 2 * math.pi - FLIP_WINDOW, flip.shape))
        rest = -math.sin(FLIP_WINDOW) / (math.pi - FLIP_WINDOW)
        t = exact_flip_rates(model, K, 0.3 + 0.7 * rest)
        v, s = jackknife(flip_stat, flip_counts(sample(model, phi, 400, rng), phi))
        zmax = max(zmax, z_of(v, s, t))
        share[name] = [t[13], t[14]]
    b = (2 * LEAKY["g0"] + LEAKY["g1"])
    t = exact_flip_rates(dict(LEAKY, e0=0.006, e1=0.006, q2=0.98), K, 0.0)
    add("flip_failures", zmax < Z_TEST and t[12] < b and share["leakage_only"][1] < 0.3
        and abs(share["static_only"][1] - 1) < 0.02, largest_z=zmax, exact_share_after_one_and_three_0=share,
        leakage_only_excess_after_three_0=t[12], fresh_leak_bound=b)

    # item 7: known amplitude error and contrast
    pulls, high = [], 0.0
    ms = np.array([1, 9, 25, 49, 97])
    ph = (np.arange(32) + 0.5) * 2 * math.pi / 32
    for i in range(200):
        eps, c = rng.uniform(-0.005, 0.005), rng.uniform(0.93, 0.995)
        coin = lambda mu: 2.0 * rng.binomial(400, 0.5 * (1 + mu)) / 400 - 1.0    # noqa: E731
        c0 = cosine_amplitude(coin(0.003 - c * np.cos(ph)), ph, 400)
        a = amplitude_profile(ms, coin(0.003 - c * np.sin(ms * math.pi * eps / 2)), 400, *c0)
        pulls.append((a["eps_percent"][0] - 100 * eps) / a["eps_percent"][1])
        high = max(high, a["contrast"])
    add("amplitude", abs(np.mean(pulls)) < 0.25 and 0.8 < np.std(pulls) < 1.25 and high <= 1.0,
        pull_mean=np.mean(pulls), pull_sd=np.std(pulls), largest_contrast=high)

    # item 9, sampled: both signs, static errors, leakage, a fixed pulse error, blocks of 6 and 8
    slopes = {}
    for name, B, w, kw in (("report_repeating_readout", 6, 1, dict(repeat=0.03)),
                           ("report_switching_and_repeating_blocks_of_8", 8, 1, None),
                           ("step_error", 6, 0, dict(step=0.03)),
                           ("step_error_with_leakage_and_static_errors", 8, 0,
                            dict(e0=0.004, e1=0.008, g0=2e-4, g1=6e-4, gdn=0.02, q2=0.97, step=0.03,
                                 t_before=0.004, t_after=0.006, delta=0.02)),
                           ("state_follows_biased_report", 6, 0, dict(follow=0.03))):
        rows = []
        for i in range(4):
            model = kw if kw is not None else dict(static, repeat=0.03 * (-1) ** i)
            K = 9 * B
            phi = tagged_angles(200, K, B, rng)
            t = position_tables(pack(sample(model, phi, 400, rng)), phi, B)
            rows.append((str(i), *jackknife(position_stat, t)))
        k = slope_fit(rows, True)["slope"]
        p = exact_positions({**(kw or dict(static, repeat=0.03)), "delta": 0.0}, B)
        slopes[name] = {"expected_to_first_order": w, "exact": p[4] / (0.6 * p[3]), "slope": k}
    add("pair_position_sampled", all(abs(x["slope"][0] - x["exact"]) < 3.5 * x["slope"][1]
                                     and abs(x["exact"] - x["expected_to_first_order"]) < 0.05
                                     and x["slope"][1] < 0.08 for x in slopes.values()), slopes=slopes)
    return {"all_pass": all(x["pass"] for x in checks.values()), "checks": checks}


# ---------------------------------------------------------------- data

def work(name: str):
    """Reduce one condition to the tables the sections need."""
    if name == "selftest":
        return name, selftest()
    layout, r, phi = load(name)
    out = {"layout": layout}
    Q = r.shape[2]
    if name in ("A0", "A1", "A2"):
        out["moments"] = second_moments(r)
        if r.shape[3] == 64:
            out["runs"] = run_table(r)
        out["mean"] = out["moments"]["mean"]
        return name, out
    if name == "B0":
        out["flips"] = [flip_counts(r[:, :, q], phi[:, q]) for q in range(Q)]
        out["contrast"] = [cosine_amplitude(*b0_products(r[:, :, q], phi[:, q]), r.shape[1]) for q in range(Q)]
        return name, out
    X = pack(r)
    N = r.shape[1]
    del r
    out["mean"] = 2.0 * pop(X) / N - 1.0
    if name in PAIR_POSITION:
        B = CONDITIONS[name][2]
        out["positions"] = {fb: [position_tables(X[:, q], phi[:, q], B, fb) for q in range(Q)] for fb in (False, True)}
    return name, out


def saved(run: str, fn: str) -> dict:
    with open(os.path.join(ROOT, run, fn), encoding="utf-8") as fh:
        return json.load(fh)


def reproduce(data: dict, sec: dict) -> dict:
    """The saved numbers this script can form with the earlier definitions."""
    rep, diag = saved(MAIN, "report.json"), saved(MAIN, "diagnostics_exploratory.json")
    out = {}
    for c in ("A0", "A1", "A2"):
        want = np.array([q["lag_spectrum"] for q in rep["conditions"][c]["per_qubit"]])
        out[f"{c}_lag_spectrum"] = bool(np.abs(paper_lags(data[c]["moments"]) - want).max() < 1.5e-6)
    f = diag["conditions"]["B0"]["flip_failures"]
    got = sec["3_flip_failures"]["qubits"]
    out["B0_joint_flip_failures"] = all(
        abs(got[str(q)]["joint_11_all_records"][0] - a["p_11"]) < 1.5e-5
        and abs(got[str(q)]["joint_00_all_records"][0] - a["p_00"]) < 1.5e-5
        and got[str(q)]["trials_after_five_1"] == a["cases_previous_five_1"] for q, a in zip(data["B0"]["layout"], f))
    f = diag["conditions"]["A0"]["runs_of_10"]
    got = sec["4_long_runs"]["A0"]
    out["A0_long_runs"] = all(abs(got[str(q)][k]["observed"] - a[w]) < 1.5e-5 for q, a in zip(data["A0"]["layout"], f)
                              for k, w in (("ones", "shots_with_run_of_1"), ("zeros", "shots_with_run_of_0")))
    return out


def analyze(data: dict) -> dict:
    A = ("A0", "A1", "A2")
    lay = {c: d["layout"] for c, d in data.items()}
    own = {c: data[c]["moments"]["own"] for c in A}
    fit = saved(MAIN, "leakage_exploratory.json")["qubits"]
    leak = {q["physical_qubit"]: (q["fit"]["params"]["g0"], q["fit"]["params"]["g1"]) for q in fit}
    build = saved(MAIN, "manifest.json")["build_report"]
    period = {c: 1e6 * (build["readout_s"] + 2 * build["sx_s"] + build[c].get("delay_dt", 0) * build["dt_s"])
              for c in A}
    sec = {
        "1_lag_spectrum": {c: lag_section(own[c], lay[c]) for c in A},
        "2_cross_qubit": cross_section({c: cross_entries(data[c]["moments"], lay[c]) for c in A}),
        "3_flip_failures": {
            "note": "conditional rates use flip steps k >= 5; share = excess with the condition over excess without; "
                    "fresh_leak_upper_bound = 2 g0 + g1 of leakage_exploratory.json",
            "qubits": flip_section(data["B0"]["flips"], lay["B0"], leak)},
        "4_long_runs": {c: run_section(data[c]["runs"], lay[c]) for c in ("A0", "A1")},
        "5_plateau_rank": {c: rank_section(own[c], lay[c]) for c in A},
        "6_lag1_excess": {
            "note": "the plateau falls with lag, so leakage at lag 1 lies above the mean of lags 2 to 4 and, for a "
                    "convex fall, above their line; both excesses still hold that remainder, which is positive",
            **{c: excess_section(own[c], lay[c]) for c in A}},
        "7_amplitude": {
            "note": "F0 has neither C2 nor B0; its contrast is bounded below by its own flip steps",
            **amplitude_section(data["B0"]["contrast"])},
        "8_last_record": {c: last_record_section(data[c]["mean"], lay[c], CONDITIONS[c][2]) for c in CONDITIONS},
        "9_pair_position": {
            "predicted_slope": {"report memory of either sign, any static errors": 1,
                                "error of the two-pulse step, fixed or dependent on the last outcome": 0,
                                "biased report with the state moved along with it": 0},
            **position_section({(c, fb): data[c]["positions"][fb] for c in PAIR_POSITION
                                for fb in (False, True)}, lay)}}
    for c in A:
        sec["1_lag_spectrum"][c]["pooled_decay_time"] = decay_time(
            sec["1_lag_spectrum"][c]["fall_same_first_records"]["pooled"], period[c])
    return sec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output")
    parser.add_argument("--selftest-only", action="store_true")
    args = parser.parse_args()
    if args.selftest_only:
        result = {"selftest": selftest()}
        ok = result["selftest"]["all_pass"]
    else:
        with Pool(2) as pool:
            data = dict(pool.imap_unordered(work, ["E0", "selftest", "B0", "E0R", "A0", "T0", "A1", "G0", "T1", "A2",
                                                   "F0"], chunksize=1))
        test = data.pop("selftest")
        sec = analyze(data)
        result = {"status": STATUS, "script": "analysis/cloud_run_main_recheck.py",
                  "units": "covariances and means of x = +-1; every [value, error] pair holds one standard error",
                  "selftest": test, "saved_numbers_reproduced": reproduce(data, sec), **sec}
        ok = test["all_pass"] and all(result["saved_numbers_reproduced"].values())
    text = json.dumps(result, indent=1)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(f"wrote {args.output}")
    else:
        print(text)
    for k, c in result["selftest"]["checks"].items():
        if not c["pass"]:
            print(f"FAILED self-test: {k}", file=sys.stderr)
    for k, c in result.get("saved_numbers_reproduced", {}).items():
        if not c:
            print(f"NOT reproduced: {k}", file=sys.stderr)
    print("all checks pass" if ok else "CHECKS FAILED", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
