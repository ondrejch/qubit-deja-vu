#!/usr/bin/env python3
"""Repetition-code impact of ancilla leakage and of a hypothetical readout memory (simulation, not data).

What do leakage episodes with the measured per-qubit rates, and a readout
memory of a size set by hand, do to a bit-flip repetition code decoded by
minimum-weight perfect matching that assumes independent measurement errors?

Model (a phenomenological, classical simulation; the code only sees bit flips):
  - d data qubits, d - 1 ancillas, T noisy syndrome rounds (T = d unless stated)
    and a final perfect data readout. In each round every data qubit flips with
    probability p, then every ancilla reports its parity check. No data flip
    occurs between the last syndrome round and the final readout.
  - With reset (default) the ancilla starts every round in |0> and is read in
    the state of its parity. Without reset it is read in the state (previous
    state xor parity), and the syndrome is the difference of two consecutive
    reports. A misread leaves the ancilla state in place.
  - Static readout errors e0 = P("1" | 0) and e1 = P("0" | 1).
  - Readout memory: after the ancilla reported "1" in the previous round, a 0
    reads "1" with extra probability m_pos and a 1 reads "0" with extra
    probability m_neg. The paper no longer reads the equator covariance as
    readout memory, so these cases test the sensitivity to a hypothetical
    effect of that size. With reset, they also assume the memory survives it.
  - Leakage: an ancilla in state s leaks with probability g_s per round (g0
    from |0>, g1 from |1>), reports "1" with probability q2 while leaked, and
    returns with probability g_dn per round (mean episode 1 / g_dn rounds). By
    default the leak acts on the readout of the round in which it starts; the
    late cases let it act from the next round on. A leaked ancilla does not
    disturb its data qubits. Without reset it ignores the parity check while
    leaked and returns in |1>.
  - Balanced reports: "random parity pattern" prepares the data in a random
    known bit string, so each check has a fixed random reference value;
    "random flip before each readout" applies a known random X to the ancilla
    and undoes it in software. Both make about half of the reports "1".

Decoder: matching on a graph that holds exactly the faults of the independent
model: data edges in the detector layers 0 to T - 1, and one time edge per
report, between layers t and t + 1 with reset, t and min(t + 2, T) without.
(Up to 18 December 2026 this script used PyMatching's repetitions = T + 1,
which adds d data edges in the final layer, where no data flip can occur:
decoder_correction in the output.) Time edges carry the average misread rate
of the case. The leak-aware graph adds, for every ancilla and every pair of
layers, an edge with the probability of an episode that starts and ends there.
It is one static graph for all shots and it is given the true leakage
parameters; the test with parameters wrong by a factor of 2 says how much that
matters.

Controls, all with independent readout errors:
  scaled          e0 and e1 times one factor, equal average misread rate over
                  the T rounds (without reset: equal average syndrome error);
  round_parity    the case's misread probability for every round and every
                  ancilla state, without the dependence between rounds;
  static          e0 and e1 unchanged.
Misread rates and factors come from an exact Markov chain of one ancilla.

Method: d = 3 with 3 rounds is an exact sum over all report records. Other
sizes use stratified Monte Carlo. The strata are the numbers of data flips, of
candidate misreads and of candidate leaks in a shot; a discarded pilot fixes
the allocation. Strata without a leak and with too few faults for any logical
failure under matching count as exactly 0. The case, its controls and all
decoders share their random numbers, and errors of ratios (1 standard error)
use the paired covariance. Every case has its own seed, derived from its name,
so results do not depend on the number of processes.

Per-qubit leak rates (RATE_SOURCES) are read at run time from saved outputs:
onsets and returns per chain step, corrected for false flags, at a step of
1.4 us and again at 5.4 us, so the length of a code round is varied with
measured rates. They average over |0> and |1>. A reset ancilla sits in |0> in
more than 90% of the first 7 rounds, so its penalty follows g0; the state-resolved
cases use the few separate estimates of g0 and g1.

Requires NumPy and PyMatching (in the Qiskit virtualenv). Exits nonzero if a
self-check fails.

  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ~/.venvs/qiskit/bin/python analysis/qec_memory_impact.py --output analysis/qec_memory_impact.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
import zlib
from dataclasses import dataclass, replace
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261224
P_DATA = 0.01
E0, E1 = 0.003, 0.008
Q2_REF = 0.99
STRIDE = 8                       # detector index = 8 * layer + check: one byte per layer
CHUNK = 8_000_000                # locations (shots * rounds * ancillas) simulated at once

ONSET = "analysis/cloud_run_leak_onset.json"
KINGSTON = "data/cloudrun/2026-10-15_main/leakage_exploratory.json"
EIG = "data/cloudrun/2026-11-19_eig/instrument_reading.json"
REVIEW = "_out/deep_review_2026-12-24/referee/device_physics_leak_from_state.json"
# State-resolved counts of the internal review (run E0; the three qubits where that count is reliable): g0 is the middle
# of its two estimates, g_dn follows from its survival over ten records. The file is not under version control.
REVIEW_COUNTS = {6: (3.6e-5, 1.17e-3, 0.0411, 0.987), 50: (3.2e-5, 3.8e-4, 0.0297, 0.992), 132: (1.20e-4, 3.6e-4, 0.0285, 0.959)}
RATE_SOURCES = {
    "onset": {"file": ONSET, "keys": "data.conditions.{T0,T1,G0,G1}.qubits[i]: onset.record.per_step, return.record.per_step.value, q2_record.value",
              "status": "exploratory, chosen after seeing the data",
              "note": "onset per step of a computational qubit, false flags removed, averaged over |0> and |1>; T0, T1 on ibm_kingston at "
                      "1.444 and 5.444 us per step, G0, G1 on ibm_fez at 1.388 and 5.388 us"},
    "onset, eigenstate run": {"file": [ONSET, EIG], "keys": "data.eigenstate_runs.E0[i].onset_per_step_check; qubits[q].prev.params.q2",
                              "status": "exploratory, chosen after seeing the data",
                              "note": "ibm_fez at 1.388 us per step; the return rate is not measured there and is set to 0.015 per step"},
    "state-resolved fit": {"file": KINGSTON, "keys": "qubits[i].fit.params: g0, g1, g_dn, q2", "status": "exploratory",
                           "note": "three-level fit to 15% of the B0 chain, 1.444 us per step; it separates g0 from g1 poorly, and on one "
                                   "synthetic chain it returned the smaller of the two within 26%"},
    "state-resolved count": {"file": REVIEW, "status": "exploratory count of an internal review; values copied by hand into REVIEW_COUNTS, "
                                                       "file not under version control",
                             "note": "ibm_fez run E0, 1.388 us per step, three of eight qubits"},
}


# ---------------------------------------------------------------- channel

@dataclass(frozen=True)
class Channel:
    e0: float = E0
    e1: float = E1
    m_pos: float = 0.0
    m_neg: float = 0.0
    g0: tuple = (0.0,)           # leak parameters: one value, or one per ancilla
    g1: tuple = (0.0,)
    g_dn: tuple = (1.0,)
    q2: tuple = (1.0,)
    late: bool = False           # leak transitions after the readout of a round
    stationary: bool = False     # leaked population at the start: its steady state for leak-in from |0>
    reset: bool = True
    pattern: bool = False        # random parity pattern
    frame: bool = False          # known random flip before each readout
    e0_t: tuple | None = None    # per-round misread probabilities (round_parity control)
    e1_t: tuple | None = None

    @property
    def leaks(self) -> bool:
        return max(self.g0) > 0 or max(self.g1) > 0

    @property
    def leak_top(self) -> float:
        return max(*self.g0, *self.g1)

    @property
    def memory(self) -> bool:
        return self.m_pos != 0.0 or self.m_neg != 0.0

    @property
    def misread_top(self) -> float:
        return max(self.e0 + self.m_pos, self.e1 + self.m_neg) if self.e0_t is None else max(*self.e0_t, *self.e1_t)

    def one(self, a: int) -> "Channel":
        """The channel of ancilla a, with leak parameters of length 1."""
        pick = lambda v: (v[a % len(v)],)
        return replace(self, g0=pick(self.g0), g1=pick(self.g1), g_dn=pick(self.g_dn), q2=pick(self.q2))

    def leaked_start(self) -> float:
        if not (self.stationary and self.leaks):
            return 0.0
        g, r = self.g0[0], self.g_dn[0]
        return g / (g + r - g * r)      # fixed point of L -> L (1 - r) + (1 - L (1 - r)) g


def leak(g0: float, g1: float | None = None, episode: float = 10.0, q2: float = Q2_REF, **kw) -> Channel:
    return Channel(g0=(g0,), g1=(g0 if g1 is None else g1,), g_dn=(1.0 / episode,), q2=(q2,), **kw)


def static_of(ch: Channel, k: float = 1.0) -> Channel:
    return Channel(e0=E0 * k, e1=E1 * k, reset=ch.reset, pattern=ch.pattern, frame=ch.frame)


# ---------------------------------------------------------------- one ancilla, exact

def chain(ch: Channel, T: int, p: float = P_DATA) -> dict:
    """Exact per-round statistics of one ancilla (leak parameters of length 1): the misread probability given
    round and ancilla state, the average misread rate q, and the average syndrome error rate."""
    f = 2 * p * (1 - p)
    g, gd, q2 = (ch.g0[0], ch.g1[0]), ch.g_dn[0], ch.q2[0]
    L0 = ch.leaked_start()
    S = {}                                        # (parity flip, reference, leaked, state, previous report) -> probability
    for ref in ((0, 1) if ch.pattern else (0,)):
        for lk, w in ((0, 1 - L0), (1, L0)):
            if w > 0:
                S[(0, ref, lk, lk if not ch.reset else 0, 0)] = w * (0.5 if ch.pattern else 1.0)

    def move(state, lk, home):
        """[(leaked, state, probability)] of one leak transition; a returning ancilla starts from `home`."""
        if not ch.leaks:
            return [(0, state, 1.0)]
        if lk:
            return [(1, state, 1 - gd), (1, home, gd * g[home]), (0, home, gd * (1 - g[home]))]
        return [(1, state, g[state]), (0, state, 1 - g[state])]

    mis, occ = np.zeros((T, 2)), np.zeros((T, 2))
    synd, ones = np.zeros(T), np.zeros(T)
    for t in range(T):
        a, b = (ch.e0, ch.e1) if ch.e0_t is None else (ch.e0_t[t], ch.e1_t[t])
        N = {}
        for (x, ref, lk, s, prev), w in S.items():
            for dx, wx in ((0, 1 - f), (1, f)):
                x1 = x ^ dx
                par = x1 ^ ref
                for fr, wf in (((0, 0.5), (1, 0.5)) if ch.frame else ((0, 1.0),)):
                    st = (par ^ fr) if ch.reset else (s ^ par)
                    for lk1, st1, wl in (move(st, lk, st if ch.reset else 1 ^ par) if not ch.late else [(lk, st, 1.0)]):
                        p1 = q2 if lk1 else (1 - b - ch.m_neg * prev if st1 else a + ch.m_pos * prev)
                        for r, wr in ((1, p1), (0, 1 - p1)):
                            pr = w * wx * wf * wl * wr
                            if pr <= 0:
                                continue
                            occ[t, st1] += pr
                            ones[t] += pr * r
                            if r != st1:
                                mis[t, st1] += pr
                            if ((r ^ fr) if ch.reset else (r ^ prev)) != par:
                                synd[t] += pr
                            for lk2, st2, w2 in (move(st1, lk1, st1 if ch.reset else 1) if ch.late else [(lk1, st1, 1.0)]):
                                key = (x1, ref, lk2, 0 if ch.reset else (1 if lk2 else st2), r)
                                N[key] = N.get(key, 0.0) + pr * w2
        S = N
    return {"q": float(mis.sum() / T), "synd": float(synd.mean()), "ones": float(ones.mean()),
            "by_state": mis / np.maximum(occ, 1e-300)}


def controls(ch: Channel, T: int, na: int) -> dict:
    """Matched controls and decoder rates from the exact chain, averaged over the ancillas."""
    chains = [chain(ch.one(a), T) for a in (range(na) if len(ch.g0) > 1 else (0,))]
    base = chain(static_of(ch), T)
    mean = lambda key: float(np.mean([c[key] for c in chains]))
    if ch.reset:
        k = mean("q") / base["q"]
    else:                                          # equal average syndrome error rate, by bisection
        lo, hi = 0.2, 50.0
        for _ in range(60):
            k = 0.5 * (lo + hi)
            lo, hi = (k, hi) if chain(static_of(ch, k), T)["synd"] < mean("synd") else (lo, k)
    scaled = static_of(ch, k)
    out = {"scale": k, "scaled": scaled, "static": static_of(ch), "q_static": base["q"],
           "q": mean("q") if ch.reset else chain(scaled, T)["q"], "synd": mean("synd"), "ones": mean("ones")}
    if ch.reset and len(ch.g0) == 1:
        e = chains[0]["by_state"]
        out["round_parity"] = replace(static_of(ch), e0_t=tuple(e[:, 0].tolist()), e1_t=tuple(e[:, 1].tolist()))
    return out


# ---------------------------------------------------------------- decoder graphs

def llr(q: float) -> float:
    return math.log((1 - q) / q)


def graph(d: int, T: int, q: float, p: float = P_DATA, reset: bool = True, leak_par: tuple | None = None):
    """Matching graph of the independent model. leak_par = (g, g_dn, q2) adds the episode edges (with reset only)."""
    import pymatching

    na = d - 1
    m = pymatching.Matching()
    node = lambda t, a: STRIDE * t + a
    for t in range(T):                             # data flips happen before the readouts of rounds 0 to T - 1
        m.add_boundary_edge(node(t, 0), fault_ids={0}, weight=llr(p))
        for i in range(1, na):
            m.add_edge(node(t, i - 1), node(t, i), fault_ids={i}, weight=llr(p))
        m.add_boundary_edge(node(t, na - 1), fault_ids={d - 1}, weight=llr(p))
    if leak_par is None:
        for t in range(T):
            for a in range(na):
                m.add_edge(node(t, a), node(min(t + (1 if reset else 2), T), a), weight=llr(q))
        return m
    assert reset, "the leak-aware graph is built for a reset ancilla"
    g, g_dn, q2 = leak_par
    for t in range(T):
        for u in range(t + 1, T + 1):
            n = u - t
            pe = g * (1 - g_dn) ** (n - 1) * q2 ** n * (g_dn if u < T else 1.0)
            if n == 1:
                pe += q * (1 - 2 * pe)
            for a in range(na):
                m.add_edge(node(t, a), node(u, a), weight=llr(pe))
    return m


def graph_repetitions(d: int, T: int, q: float, p: float = P_DATA):
    """The graph used up to 18 December 2026, with d data edges too many in the final layer (kept for the record)."""
    import pymatching

    H = np.zeros((d - 1, d), np.uint8)
    for i in range(d - 1):
        H[i, i] = H[i, i + 1] = 1
    return pymatching.Matching.from_check_matrix(H, weights=llr(p), repetitions=T + 1, timelike_weights=llr(q))


def failures(matching, D: np.ndarray, xf: np.ndarray) -> np.ndarray:
    """Logical failure per shot. With the correct graph the residual is all 0 or all 1, so data qubit 0 decides."""
    fail = (xf & 1).astype(bool)
    hit = D.any(axis=1)
    if hit.any():
        pred = matching.decode_batch(D[hit], bit_packed_shots=True)
        fail[hit] ^= pred[:, 0].astype(bool)
    return fail


# ---------------------------------------------------------------- simulator (one byte per round, bit i = qubit i)

def pack(b: np.ndarray) -> np.ndarray:
    return np.packbits(b, axis=-1, bitorder="little")[..., 0]


class Shared:
    """Random numbers shared by all channels of one batch. The misread uniform of a location is below tau exactly at
    the candidate locations `cand`; `v` places it inside its part, so stratifying on the candidates leaves it uniform."""

    def __init__(self, d, T, flips, cand, tau, rng, leak_cand=None, start=None, pattern=False, frame=False):
        n, self.T, self.na, self.tau = flips.shape[0], T, d - 1, tau
        self.mask = np.uint8((1 << (d - 1)) - 1)
        x = np.bitwise_xor.accumulate(flips, axis=1)
        self.xf = x[:, -1].copy()
        self.par = (x ^ (x >> 1)) & self.mask                   # parity relative to its reference value
        self.cand = cand
        self.v = rng.random((n, T, self.na), dtype=np.float32)
        self.leak_cand, self.start = leak_cand, start
        if leak_cand is not None:
            self.thin = rng.random((n, T, self.na), dtype=np.float32)
            self.back = rng.random((n, T, self.na), dtype=np.float32)
        self.ref = rng.integers(0, 1 << self.na, n, dtype=np.uint8)[:, None] if pattern else np.zeros((n, 1), np.uint8)
        self.frame = rng.integers(0, 1 << self.na, (n, T), dtype=np.uint8) if frame else None

    def below(self, e) -> np.ndarray:
        """Packed (shots, T) mask of the misread uniform being below e <= tau (a number, or one per round)."""
        e = np.asarray(e, float)
        assert np.all(e <= self.tau * (1 + 1e-12)), "tau covers every misread probability"
        thr = (e / self.tau).astype(np.float32)
        return pack(self.v < (thr if e.ndim == 0 else thr[None, :, None])) & self.cand


def simulate(ch: Channel, sh: Shared) -> np.ndarray:
    """Detection events (shots, T + 1), one byte per layer; known flips and reference values are undone."""
    mask = sh.mask
    par = sh.par ^ sh.ref                                       # physical parity
    r0, r1 = (sh.below(e) for e in ((ch.e0, ch.e1) if ch.e0_t is None else (ch.e0_t, ch.e1_t)))
    leaking = ch.leaks and sh.leak_cand is not None
    if not leaking and not ch.memory:
        st = (par ^ sh.frame if sh.frame is not None else par) if ch.reset else np.bitwise_xor.accumulate(par, axis=1)
        rep = st ^ ((st & r1) | (~st & r0 & mask))
    else:
        r0m = sh.below(ch.e0 + ch.m_pos) if ch.memory else r0
        r1m = sh.below(ch.e1 + ch.m_neg) if ch.memory else r1
        n, T, na = par.shape[0], sh.T, sh.na
        rep = np.empty((n, T), np.uint8)
        prev, lk, s = (np.zeros(n, np.uint8) for _ in range(3))
        if leaking:
            col = lambda v: np.array([v[a % len(v)] for a in range(na)])
            on0, on1 = (pack(sh.thin < (col(g) / ch.leak_top).astype(np.float32)) & sh.leak_cand for g in (ch.g0, ch.g1))
            back = pack(sh.back < col(ch.g_dn).astype(np.float32))
            high = pack(sh.v < ((col(ch.q2) - sh.tau) / (1 - sh.tau)).astype(np.float32)) | sh.cand    # leaked: reports "1"
            if sh.start is not None:
                lk = sh.start.copy()

        def move(lk, st, t):
            """Return first, then leak in from the current state (without reset a returned ancilla is in |1>)."""
            ret = lk & back[:, t]
            lk = lk & ~ret
            if not ch.reset:
                st = (st & ~ret) | (ret if ch.late else ret & ~par[:, t])
            return lk | (~lk & ((st & on1[:, t]) | (~st & on0[:, t]))), st

        for t in range(T):
            st = (par[:, t] ^ sh.frame[:, t] if sh.frame is not None else par[:, t]) if ch.reset else s ^ par[:, t]
            if leaking and not ch.late:
                lk, st = move(lk, st, t)
            wrong = (st & ((prev & r1m[:, t]) | (~prev & r1[:, t]))) | (~st & ((prev & r0m[:, t]) | (~prev & r0[:, t])))
            r = st ^ wrong
            if leaking:
                r = (~lk & r) | (lk & high[:, t])
            rep[:, t] = prev = r & mask
            if leaking and ch.late:
                lk, st = move(lk, st, t)
            s = st | lk
    if sh.frame is not None:
        rep = rep ^ sh.frame
    if not ch.reset:
        rep = np.concatenate([rep[:, :1], rep[:, 1:] ^ rep[:, :-1]], axis=1)
    rep = rep ^ sh.ref
    return np.concatenate([rep[:, :1], rep[:, 1:] ^ rep[:, :-1], rep[:, -1:] ^ sh.par[:, -1:]], axis=1)


# ---------------------------------------------------------------- stratified sampling

class Counter:
    """n independent locations with hit probability q, and bins of the number of hits (the last bin is open)."""

    def __init__(self, n: int, q: float, nbins: int):
        self.n = n
        mean = n * q
        top = min(n, math.ceil(mean + 12 * math.sqrt(mean) + 12))
        self.pmf = np.array([math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(q)
                                      + (n - k) * math.log1p(-q)) for k in range(top + 1)])
        width = max(1, int(round(mean / 1.6)))
        edges = [min(i * width, top) for i in range(nbins)]
        self.bins = [(a, (b - 1) if b is not None else top) for a, b in zip(edges, edges[1:] + [None]) if b is None or b > a]
        self.weights = [float(self.pmf[a:b + 1].sum()) for a, b in self.bins]

    def draw(self, b: int, n: int, width: int, rng) -> np.ndarray:
        """(n, self.n / width) packed hits at distinct uniform locations, given that the count lies in bin b."""
        a, z = self.bins[b]
        out = np.zeros((n, self.n // width), np.uint8)
        if z == 0:
            return out
        k = rng.choice(np.arange(a, z + 1), size=n, p=self.pmf[a:z + 1] / self.pmf[a:z + 1].sum()) if z > a else np.full(n, a)
        top = int(k.max())
        idle = np.arange(top)[None, :] >= k[:, None]
        own = self.n + np.arange(top)
        pos = np.where(idle, own, rng.integers(0, self.n, (n, top)))
        bad = np.arange(n)
        while top > 1 and bad.size:                               # redraw shots with a repeated location
            srt = np.sort(pos[bad], axis=1)
            bad = bad[(srt[:, 1:] == srt[:, :-1]).any(axis=1)]
            pos[bad] = np.where(idle[bad], own, rng.integers(0, self.n, (bad.size, top)))
        for j in range(top):
            i = np.nonzero(~idle[:, j])[0]
            out[i, pos[i, j] // width] |= (1 << (pos[i, j] % width)).astype(np.uint8)
        return out


@dataclass
class Arm:
    name: str
    channel: Channel
    matching: object


def run_stratified(d, T, arms, time_weight, goals, rng, pilot=2500, cap=30_000_000, plain=0):
    """Paired estimate of the logical error of every arm. arms[0] is the case; time_weight is the largest weight of a
    time edge in any graph. goals: [(arm, arm, relative error)] fix the number of shots after the pilot.
    plain > 0 samples that many shots without strata instead (a cross-check)."""
    na, ch, nA = d - 1, arms[0].channel, len(arms)
    tau, g, L0 = max(a.channel.misread_top for a in arms), ch.leak_top, ch.leaked_start()
    long = T > 30
    KC = Counter(T * d, P_DATA, 6 if long else d + (3 if T > 2 * d else 1))
    MC = Counter(T * na, tau, 4 if long else 5)
    JC = Counter(T * na, g, 3) if g > 0 else None
    IC = Counter(na, L0, 2) if L0 > 0 else None

    def batch(n, key):
        """Failure flags (n, arms); key = None draws everything without strata."""
        if key is None:
            draw = lambda q, w: pack(rng.random((n, T, w)) < q)
            fl, cd = draw(P_DATA, d), draw(tau, na)
            lc = draw(g, na) if JC else None
            st = pack(rng.random((n, na)) < L0) if IC else None
        else:
            k, m, j, i = key
            fl, cd = KC.draw(k, n, d, rng), MC.draw(m, n, na, rng)
            quiet = JC is None or (j == 0 and i == 0)
            lc = None if quiet else JC.draw(j, n, na, rng)
            st = None if quiet or IC is None else IC.draw(i, n, na, rng)[:, 0]
        sh = Shared(d, T, fl, cd, tau, rng, lc, st, ch.pattern, ch.frame)
        F, done, seen = np.empty((n, nA), bool), {}, {}
        for a, arm in enumerate(arms):
            if arm.channel not in done:
                done[arm.channel] = simulate(arm.channel, sh)
            D = done[arm.channel]
            if id(arm.matching) in seen:            # same graph and same data: decode only the shots that differ
                b, D0 = seen[id(arm.matching)]
                new = (D != D0).any(axis=1)
                F[:, a] = F[:, b]
                F[new, a] = failures(arm.matching, D[new], sh.xf[new])
            else:
                seen[id(arm.matching)] = (a, D)
                F[:, a] = failures(arm.matching, D, sh.xf)
        return F

    def many(n, key):
        J = np.zeros((nA, nA))
        size = max(2000, CHUNK // (T * na))
        for lo in range(0, n, size):
            F = batch(min(size, n - lo), key).astype(np.float64)
            J += F.T @ F
        return J

    zero = 0
    if plain:
        w, n, J = np.ones(1), np.array([float(plain)]), many(plain, None)[None]
    else:
        keys, w = [], []
        for k, m, j, i in itertools.product(range(len(KC.bins)), range(len(MC.bins)), range(len(JC.bins) if JC else 1),
                                            range(len(IC.bins) if IC else 1)):
            # Matching fails only if the faults weigh at least as much as the correction, which holds at least
            # d - K data edges: with no leak, K data flips and M misreads need (2 K - d) w_data + M w_time >= 0.
            kt, mt = KC.bins[k][1], MC.bins[m][1]
            if j == 0 and i == 0 and (2 * kt - d) * llr(P_DATA) + mt * time_weight < -1e-9:
                zero += 1
                continue
            keys.append((k, m, j, i))
            w.append(KC.weights[k] * MC.weights[m] * (JC.weights[j] if JC else 1.0) * (IC.weights[i] if IC else 1.0))
        w = np.array(w)
        first = np.array([many(pilot, key) for key in keys]) / pilot
        f = np.einsum("saa->sa", first)
        P = np.maximum((w[:, None] * f).sum(axis=0), 1e-12)
        need = np.zeros(len(keys))
        idx = {arm.name: a for a, arm in enumerate(arms)}
        for A, B, rel in goals:                    # variance of F_A / P_A - F_B / P_B per stratum, plus a floor
            a, b = idx[A], idx[B]
            if a == b:                             # goal on the rate itself
                need = np.maximum(need, (sd := w * np.sqrt(f[:, a] * (1 - f[:, a]) + 0.1 / pilot) / P[a]) * sd.sum() / rel ** 2)
                continue
            sq = f[:, a] / P[a] ** 2 + f[:, b] / P[b] ** 2 - 2 * first[:, a, b] / (P[a] * P[b])
            var = np.maximum(sq - (f[:, a] / P[a] - f[:, b] / P[b]) ** 2, 0) + 0.1 / pilot / (P[a] * P[b])
            sd = w * np.sqrt(var)
            need = np.maximum(need, sd * sd.sum() / rel ** 2)
        need *= min(1.0, cap / need.sum())
        # at least so many shots that one failure in a stratum moves no rate by more than about 1.5%
        n = np.ceil(np.maximum(np.maximum(need, w / (0.015 * P.min())), 1000)).astype(np.int64)
        J = np.array([many(int(c), key) for c, key in zip(n, keys)])
        n = n.astype(float)
    F = J / n[:, None, None]
    f = np.einsum("saa->sa", F)
    P = (w[:, None] * f).sum(axis=0)
    cov = (w[:, None, None] ** 2 * (F - f[:, :, None] * f[:, None, :]) / n[:, None, None]).sum(axis=0)
    unseen = float((w * np.where(f[:, 1] == 0, 3.0 / n, 0.0)).max())
    return {"names": [a.name for a in arms], "P": P, "cov": cov, "shots": int(n.sum()), "strata": len(w), "zero_strata": zero,
            "largest_unseen_stratum95": unseen}


def ratio(est: dict, a: str, b: str) -> list:
    i, j = est["names"].index(a), est["names"].index(b)
    P, C = est["P"], est["cov"]
    if P[i] <= 0 or P[j] <= 0:
        return [None, None]
    v = C[i, i] / P[i] ** 2 + C[j, j] / P[j] ** 2 - 2 * C[i, j] / (P[i] * P[j])
    r = P[i] / P[j]
    return [float(f"{r:.5g}"), float(f"{r * math.sqrt(max(v, 0.0)):.2g}")]


# ---------------------------------------------------------------- exact sum at d = 3 (separate code, plain loops)

def exact_joint(ch: Channel, T: int, d: int = 3, p: float = P_DATA) -> dict:
    """{(final data, syndrome record): probability}, by enumerating every event of every round. The record holds
    the syndromes as the decoder sees them (reference values and known flips removed)."""
    na = d - 1
    bits = lambda v, n: tuple((v >> i) & 1 for i in range(n))
    chs = [ch.one(a) for a in range(na)]
    states = {}
    for ref in (range(1 << na) if ch.pattern else (0,)):
        for lk in itertools.product((0, 1), repeat=na):
            w = 1.0 / (1 << na if ch.pattern else 1)
            for a, b in enumerate(lk):
                w *= chs[a].leaked_start() if b else 1 - chs[a].leaked_start()
            if w > 0:
                states[(0, ref, lk, (0,) * na, (0,) * na, ())] = w

    def ancilla(c, par, lk, s, prev, t):
        """Outcomes [(probability, leaked, state, report, syndrome)] of one ancilla in one round."""
        out = {}
        a0, a1 = (c.e0, c.e1) if c.e0_t is None else (c.e0_t[t], c.e1_t[t])

        def move(level, home):                                  # level 2 is the leaked one
            stay, base, w = [], level, 1.0
            if level == 2:
                stay, base, w = [(1 - c.g_dn[0], 2)], home, c.g_dn[0]
            g = (c.g0[0], c.g1[0])[base] if c.leaks else 0.0
            return stay + [(w * g, 2), (w * (1 - g), base)]

        for fr in ((0, 1) if c.frame else (0,)):
            level = 2 if lk else (par ^ fr if c.reset else s ^ par)
            for w1, lev in (move(level, par ^ fr if c.reset else 1 ^ par) if not c.late else [(1.0, level)]):
                p1 = c.q2[0] if lev == 2 else (1 - a1 - c.m_neg * prev if lev == 1 else a0 + c.m_pos * prev)
                for r, w2 in ((1, p1), (0, 1 - p1)):
                    for w3, lev2 in (move(lev, par ^ fr if c.reset else 1) if c.late else [(1.0, lev)]):
                        key = (int(lev2 == 2), 0 if c.reset or lev2 == 2 else lev2, r if (c.memory or not c.reset) else 0,
                               r ^ fr if c.reset else r ^ prev)
                        out[key] = out.get(key, 0.0) + w1 * w2 * w3 * (0.5 if c.frame else 1.0)
        return [(w, *key) for key, w in out.items() if w > 0]

    for t in range(T):
        new = {}
        for (x, ref, lk, s, prev, hist), w in states.items():
            for fl in range(1 << d):
                k = bin(fl).count("1")
                x1 = x ^ fl
                xb, rb = bits(x1, d), bits(ref, na)
                opts = [ancilla(chs[a], xb[a] ^ xb[a + 1] ^ rb[a], lk[a], s[a], prev[a], t) for a in range(na)]
                for combo in itertools.product(*opts):
                    pr = w * p ** k * (1 - p) ** (d - k)
                    syn = 0
                    for a, o in enumerate(combo):
                        pr *= o[0]
                        syn |= (o[4] ^ rb[a]) << a
                    key = (x1, ref, tuple(o[1] for o in combo), tuple(o[2] for o in combo), tuple(o[3] for o in combo), hist + (syn,))
                    new[key] = new.get(key, 0.0) + pr
        states = new
    joint = {}
    for (x, _ref, _lk, _s, _prev, hist), w in states.items():
        joint[(x, hist)] = joint.get((x, hist), 0.0) + w
    return joint


def exact_failure(joint: dict, decode, d: int = 3) -> float:
    """Logical error of a decoder; decode maps detection events (n, T + 1, d - 1) to the flip of data qubit 0."""
    keys = list(joint)
    T, na = len(keys[0][1]), d - 1
    D = np.zeros((len(keys), T + 1, na), np.uint8)
    for i, (x, hist) in enumerate(keys):
        rows = [0, *hist, (x ^ (x >> 1)) & ((1 << na) - 1)]
        for t in range(T + 1):
            for a in range(na):
                D[i, t, a] = ((rows[t] ^ rows[t + 1]) >> a) & 1
    pred = decode(D)
    return math.fsum(joint[k] for k, c in zip(keys, pred) if (k[0] & 1) != c)


def by_layer(matching):
    return lambda D: matching.decode_batch(pack(D), bit_packed_shots=True)[:, 0]


# ---------------------------------------------------------------- one case

WRONG = [(0.5, 1), (2, 1), (1, 0.5), (1, 2), (0.5, 0.5), (0.5, 2), (2, 0.5), (2, 2)]


def build_arms(ch: Channel, d: int, T: int, wrong: bool = False, few: bool = False) -> tuple:
    c = controls(ch, T, d - 1)
    plain, stat = graph(d, T, c["q"], reset=ch.reset), graph(d, T, c["q_static"], reset=ch.reset)
    arms = [Arm("case", ch, plain), Arm("scaled", c["scaled"], plain), Arm("static", c["static"], stat)]
    if "round_parity" in c and not few:
        arms.append(Arm("round_parity", c["round_parity"], plain))
    if not few and ch.reset and not (ch.pattern or ch.frame or ch.late) and len(ch.g0) == 1 and ch.g0[0] > 0:
        g, r, q2 = ch.g0[0], ch.g_dn[0], ch.q2[0]
        arms.append(Arm("leak_aware", ch, graph(d, T, c["q_static"], leak_par=(g, r, q2))))
        for fg, fe in (WRONG if wrong else ()):
            arms.append(Arm(f"g x{fg:g}, episode x{fe:g}", ch, graph(d, T, c["q_static"], leak_par=(g * fg, r / fe, q2))))
    c["time_weight"] = llr(min(c["q"], c["q_static"]))
    return arms, c


def run_case(job: tuple) -> tuple:
    group, name, ch, d, T, opt = job
    t0 = time.time()
    arms, c = build_arms(ch, d, T, opt.get("wrong", False), opt.get("few", False))
    row = {"d": d, "rounds": T}
    if d == 3 and T == 3:
        row["method"] = "exact"
        P, joint = {}, {}
        for arm in arms:
            if arm.channel not in joint:
                joint[arm.channel] = exact_joint(arm.channel, T)
            P[arm.name] = exact_failure(joint[arm.channel], by_layer(arm.matching))
        se = dict.fromkeys(P, 0.0)
        rat = lambda a, b: [float(f"{P[a] / P[b]:.5g}"), 0.0]
    else:
        rng = np.random.default_rng([SEED, zlib.crc32(f"{group}|{name}|{d}|{T}".encode())])
        rel = opt.get("rel", 0.004 if ch.memory and not ch.leaks else 0.02)
        goals = [("case", "scaled", rel), ("case", "static", rel * 1.25)] if ch != static_of(ch) else [("case", "case", rel)]
        if any(a.name == "leak_aware" for a in arms):
            goals.append(("leak_aware", "scaled", rel))
        est = run_stratified(d, T, arms, c["time_weight"], goals, rng)
        P = dict(zip(est["names"], est["P"]))
        se = dict(zip(est["names"], np.sqrt(np.diag(est["cov"]))))
        rat = lambda a, b: ratio(est, a, b)
        row.update(method="stratified Monte Carlo", shots=est["shots"], strata=est["strata"], zero_strata=est["zero_strata"],
                   largest_unseen_stratum95=float(f"{est['largest_unseen_stratum95']:.1e}"))
    row["misread_rate"] = float(f"{c['q']:.5g}")
    row["control_scale"] = float(f"{c['scale']:.5g}")
    row["fraction_reports_1"] = float(f"{c['ones']:.4g}")
    if not ch.reset:
        row["syndrome_error_rate"] = float(f"{c['synd']:.5g}")
    wrong_names = {f"g x{a:g}, episode x{b:g}" for a, b in WRONG}
    row["logical_error"] = {a: [float(f"{P[a]:.5g}"), float(f"{se[a]:.2g}")] for a in P if a not in wrong_names}
    row["ratio_to_scaled"] = rat("case", "scaled")
    if "round_parity" in P:
        row["ratio_to_round_parity"] = rat("case", "round_parity")
    row["ratio_to_static"] = rat("case", "static")
    row["scaled_to_static"] = rat("scaled", "static")
    if "leak_aware" in P:
        for key, b in (("scaled", "scaled"), ("static", "static"), ("plain", "case")):
            row[f"leak_aware_to_{key}"] = rat("leak_aware", b)
        if opt.get("wrong"):
            row["leak_aware_wrong_parameters"] = {a: {"to_scaled": rat(a, "scaled"), "to_true_parameters": rat(a, "leak_aware")}
                                                  for a in P if a in wrong_names}
    if T > d:
        per = lambda x: 0.5 * (1 - (1 - 2 * x) ** (1 / T))
        row["per_round"] = {a: float(f"{per(P[a]):.4g}") for a in ("case", "scaled", "static")}
        row["per_round_ratio_to_scaled"] = float(f"{per(P['case']) / per(P['scaled']):.4g}")
    return group, name, row, time.time() - t0


# ---------------------------------------------------------------- cases

TABLE = {
    "negative memory 0.2%": Channel(m_neg=0.002),
    "negative memory 0.4%": Channel(m_neg=0.004),
    "positive memory 0.4%": Channel(m_pos=0.004),
    "leakage episodes": leak(5e-4),
    "negative memory 0.4% + leakage": leak(5e-4, m_neg=0.004),
    "leakage, g 1e-4": leak(1e-4),
    "leakage, g 2e-3": leak(2e-3),
    "leakage, 3-round episodes": leak(5e-4, episode=3),
    "leakage, 30-round episodes": leak(5e-4, episode=30),
}
SHORT, LONG = "round of 1.4 us", "round of 5.4 us"


def measured_rates() -> list:
    """Per-qubit leak parameters per chain step."""
    load = lambda path: json.load(open(os.path.join(ROOT, path), encoding="utf-8"))
    out = []
    add = lambda kind, proc, run, step, q, g0, g1, g_dn, q2, **kw: out.append(
        {"kind": kind, "processor": proc, "run": run, "round": step, "qubit": int(q), "g0": g0, "g1": g1, "g_dn": g_dn, "q2": q2, **kw})
    on = load(ONSET)["data"]
    for proc, run, step in (("ibm_kingston", "T0", SHORT), ("ibm_fez", "G0", SHORT), ("ibm_kingston", "T1", LONG), ("ibm_fez", "G1", LONG)):
        for q in on["conditions"][run]["qubits"]:
            o = q["onset"]["record"]
            assert o["identified"], "only identified onsets are used"
            add("onset", proc, run, step, q["qubit"], o["per_step"], o["per_step"], q["return"]["record"]["per_step"]["value"], q["q2_record"]["value"],
                relative_se=max(o["relative_se_set"], o["relative_se_time"]))
    fit = load(EIG)["qubits"]
    for q in on["eigenstate_runs"]["E0"]:
        g = q["onset_per_step_check"]
        add("onset, eigenstate run", "ibm_fez", "E0", SHORT, q["qubit"], g, g, 0.015, fit[str(q["qubit"])]["prev"]["params"]["q2"], relative_se=q["relative_se"])
    for q in load(KINGSTON)["qubits"]:
        f = q["fit"]["params"]
        add("state-resolved fit", "ibm_kingston", "B0", SHORT, q["physical_qubit"], f["g0"], f["g1"], f["g_dn"], f["q2"])
    for q, (g0, g1, g_dn, q2) in REVIEW_COUNTS.items():
        add("state-resolved count", "ibm_fez", "E0", SHORT, q, g0, g1, g_dn, q2)
    return out


def label(q: dict) -> str:
    return f"{q['processor']} {q['run']} qubit {q['qubit']}"


def jobs(rates: list) -> list:
    J = []
    add = lambda group, name, ch, d, T=None, **opt: J.append((group, name, ch, d, T or d, opt))
    for name, ch in TABLE.items():
        for d in (3, 5, 7):
            add("table", name, ch, d, rel=0.004 if ch.memory and not ch.leaks else (0.006 if d == 5 else 0.018))
    for d in (3, 5, 7):
        add("static", "static errors only", Channel(), d, rel=0.008)
    ref = TABLE["leakage episodes"]
    # One code round is taken as one chain step, so the rates per step are rates per round, at two step lengths.
    for q in rates:
        nm, ch, g = label(q), leak(q["g0"], q["g1"], 1 / q["g_dn"], q["q2"]), f"measured {q['kind']}, {q['round']}"
        add(g, nm, ch, 7, rel=0.025)
        add(g + ", 21 rounds", nm, ch, 7, 21, rel=0.035)
        if q["kind"] in ("onset", "state-resolved count"):
            add(g + ", 70 rounds", nm, ch, 7, 70, rel=0.06, few=q["kind"] != "onset")
        if q["round"] == SHORT and q["kind"] != "onset, eigenstate run":
            add(g + ", no reset, random parity pattern", nm, replace(ch, reset=False, pattern=True), 7, rel=0.03)
        if q["kind"] == "onset":                                # the same average onset, but mostly from |1>
            split = leak(2 * q["g0"] / 11, 20 * q["g0"] / 11, 1 / q["g_dn"], q["q2"])
            add(g + ", split with g1 = 10 g0", nm, split, 7, rel=0.03, few=True)
            if q["round"] == SHORT:
                add(g + ", split with g1 = 10 g0, 21 rounds", nm, split, 7, 21, rel=0.04, few=True)
    for run, name in (("T0", "the six ibm_kingston qubits as the six ancillas"), ("G0", "the six ibm_fez qubits as the six ancillas")):
        k = [q for q in rates if q["run"] == run]
        ch = Channel(**{n: tuple(q[n] for q in k) for n in ("g0", "g1", "g_dn", "q2")})
        add("measured onset, mixed code", f"{name}, {run}, 7 rounds", ch, 7)
        add("measured onset, mixed code", f"{name}, {run}, 21 rounds", ch, 7, 21, rel=0.03)
    # which state the leak-in starts from
    for g in (3e-5, 1e-4, 2.5e-4, 5e-4):
        add("state dependence", f"leak-in from |0> only, g0 {g:g}", leak(g, 0.0), 7)
    for g in (5e-4, 1.8e-3):
        add("state dependence", f"leak-in from |1> only, g1 {g:g}", leak(0.0, g), 7)
        add("state dependence", f"leak-in from |1> only, g1 {g:g}, random flip before each readout", leak(0.0, g, frame=True), 7)
        add("state dependence", f"leak-in from |1> only, g1 {g:g}, no reset, random parity pattern", leak(0.0, g, reset=False, pattern=True), 7)
    add("state dependence", "reference leakage with q2 0.8", leak(5e-4, q2=0.8), 7)
    # rounds, stationary start, leak-aware graph with wrong parameters
    add("rounds", "leakage episodes, 7 rounds", ref, 7, wrong=True)
    for T in (21, 70):
        add("rounds", f"leakage episodes, {T} rounds", ref, 7, T, rel=0.025 if T == 21 else 0.035, wrong=True)
        add("rounds", f"negative memory 0.4%, {T} rounds", TABLE["negative memory 0.4%"], 7, T, rel=0.02)
    add("rounds", "leakage episodes, 25 rounds", ref, 5, 25)
    for d, T in ((3, 3), (5, 5), (7, 7), (7, 21)):
        add("rounds", f"leakage episodes, stationary start, {T} rounds", replace(ref, stationary=True), d, T)
    for d in (3, 5, 7):
        add("late leak", "leakage episodes, first visible one round later", replace(ref, late=True), d)
    for tag, pat in (("data start in all zeros", False), ("random parity pattern", True)):
        for d, T in ((3, 3), (5, 5), (7, 7), (7, 21), (7, 70)):
            if T < 70 or pat:
                add("no reset", f"leakage episodes, {tag}, {T} rounds", replace(ref, reset=False, pattern=pat), d, T, rel=0.02 if T == d else 0.03)
    for d in (3, 5, 7):
        for m, ch in (("negative memory 0.4%", Channel(m_neg=0.004)), ("positive memory 0.4%", Channel(m_pos=0.004))):
            add("no reset", f"{m}, random parity pattern", replace(ch, reset=False, pattern=True), d)
    for m, ch in (("negative memory 0.2%", TABLE["negative memory 0.2%"]), ("negative memory 0.4%", TABLE["negative memory 0.4%"]),
                  ("positive memory 0.4%", TABLE["positive memory 0.4%"]), ("leakage episodes", ref)):
        for d in (3, 5, 7):
            add("balanced reports", f"{m}, random flip before each readout", replace(ch, frame=True), d)
            add("balanced reports", f"{m}, random parity pattern", replace(ch, pattern=True), d)
    return J


# ---------------------------------------------------------------- self-checks

def check_graph(d: int, T: int, reset: bool) -> tuple:
    """Inject every single fault of the independent model into the simulator and compare its detection events with
    the graph, edge by edge (ends, weight, data qubit). Returns (edges, layers with data edges)."""
    na, q, want, have = d - 1, 0.004, {}, {}
    faults = [("data", t, i) for t in range(T) for i in range(d)] + [("read", t, a) for t in range(T) for a in range(na)]
    fl, cd = np.zeros((len(faults), T), np.uint8), np.zeros((len(faults), T), np.uint8)
    for j, (kind, t, i) in enumerate(faults):
        (fl if kind == "data" else cd)[j, t] = 1 << i
    D = simulate(Channel(e0=0.5, e1=0.5, reset=reset), Shared(d, T, fl, cd, 0.5, np.random.default_rng(0)))
    for row, (kind, t, i) in zip(D, faults):
        ev = tuple(STRIDE * u + a for u in range(T + 1) for a in range(8) if (row[u] >> a) & 1)
        assert 1 <= len(ev) <= 2 and ev not in want, "a single fault gives one or two detection events of its own"
        want[ev] = ((i,) if kind == "data" else (), round(llr(P_DATA if kind == "data" else q), 9))
    for a, b, at in graph(d, T, q, reset=reset).edges():
        ev = tuple(sorted(v for v in (a, b) if v is not None))
        assert ev not in have, "one edge per pair of detectors"
        have[ev] = (tuple(sorted(at["fault_ids"])), round(at["weight"], 9))
    assert have == want, f"graph edges differ from the single faults at d = {d}, T = {T}, reset = {reset}"
    return len(have), len({ev[0] // STRIDE for ev, (ids, _) in have.items() if ids})


CHECK_CHANNELS = {
    "static": Channel(), "memory": Channel(m_neg=0.1, m_pos=0.05), "leak": leak(0.02, 0.06, 4, 0.9),
    "late": leak(0.03, 0.05, 4, 0.9, late=True), "stationary": leak(0.01, 0.01, 5, 0.9, stationary=True),
    "frame": leak(0.02, 0.06, 4, 0.9, frame=True, m_neg=0.05), "pattern": leak(0.02, 0.05, 4, 0.9, pattern=True, m_pos=0.05),
    "no reset": Channel(reset=False, m_neg=0.05), "no reset, leak": leak(0.02, 0.06, 4, 0.9, reset=False, pattern=True),
    "no reset, late": leak(0.03, 0.05, 4, 0.9, reset=False, late=True),
    "two ancillas differ": Channel(g0=(0.01, 0.04), g1=(0.05, 0.0), g_dn=(0.2, 0.4), q2=(0.95, 0.7)),
}
PLAIN = {"leakage": leak(5e-4), "no reset": leak(5e-4, reset=False, pattern=True)}
CHECKS = [("graph", "")] + [("exact", k) for k in CHECK_CHANNELS] + [("plain", k) for k in PLAIN]


def self_check(which: tuple) -> tuple:
    """One independent block of checks: (which, number of checks, details)."""
    kind, name = which
    n, info = 0, {}
    rng = np.random.default_rng([SEED, zlib.crc32("|".join(which).encode())])

    def ok(what, cond):
        nonlocal n
        n += 1
        if not cond:
            raise AssertionError(what)

    if kind == "graph":
        for d, T in ((3, 2), (3, 3), (5, 5), (7, 7), (7, 21)):
            for reset in (True, False):
                edges, layers = check_graph(d, T, reset)
                ok("one edge per data flip and per report", edges == T * d + T * (d - 1))
                ok("data edges in T layers", layers == T)
        # the minimal case: the middle data qubit flips in the last round and ancilla 0 misreads there
        D = np.zeros((1, 4, 2), np.uint8)
        D[0, 2, 1] = D[0, 3, 0] = 1
        q = chain(Channel(), 3)["q"]
        new, old = graph(3, 3, q), graph_repetitions(3, 3, q)
        ok("the minimal case decodes to the middle qubit", new.decode_batch(pack(D), bit_packed_shots=True).tolist() == [[0, 1, 0]])
        ok("the earlier graph fails the minimal case", old.decode_batch(D.reshape(1, -1)).tolist() == [[1, 0, 1]])
        joint = exact_joint(Channel(), 3)
        ok("the exact joint sums to 1", abs(math.fsum(joint.values()) - 1) < 1e-12)
        info = {"exact_d3_static": exact_failure(joint, by_layer(new)),
                "exact_d3_static_earlier_graph": exact_failure(joint, lambda D: old.decode_batch(D.reshape(len(D), -1))[:, 0]),
                "edges_d3": new.num_edges, "edges_d3_earlier_graph": old.num_edges}
        ok("the exact static rate at d = 3 is 1.5413e-3", abs(info["exact_d3_static"] - 1.5413e-3) < 5e-8)
        fl = pack(rng.random((50000, 7, 7)) < 0.03)
        sh = Shared(7, 7, fl, pack(rng.random((50000, 7, 6)) < 0.02), 0.02, rng)
        D = simulate(Channel(e0=0.02, e1=0.02), sh)
        res = graph(7, 7, 0.02).decode_batch(D, bit_packed_shots=True) ^ ((sh.xf[:, None] >> np.arange(7)) & 1).astype(np.uint8)
        ok("the residual is all 0 or all 1", bool(np.all(res == res[:, :1])))
        ok("the leak-aware graph joins every pair of layers of an ancilla", graph(3, 3, q, leak_par=(5e-4, 0.1, 0.99)).num_edges == 3 * 3 + 2 * 6)
    elif kind == "exact":
        # plain and stratified sampling, and the one-ancilla chain, against the exact sum for every kind of channel
        ch = CHECK_CHANNELS[name]
        arms, c = build_arms(ch, 3, 3)
        joint = {a.channel: exact_joint(a.channel, 3) for a in arms}
        exact = [exact_failure(joint[a.channel], by_layer(a.matching)) for a in arms]
        z = []
        for mode in ({"plain": 1_500_000}, {}):
            est = run_stratified(3, 3, arms, c["time_weight"], [("case", "scaled", 0.004), ("case", "static", 0.01)], rng, cap=3_000_000, **mode)
            z.append([round(float((est["P"][a] - exact[a]) / math.sqrt(est["cov"][a, a])), 2) for a in range(len(arms))])
        info = {"arms": [a.name for a in arms], "exact": [float(f"{v:.5g}") for v in exact], "z_plain": z[0], "z_stratified": z[1]}
        ok(f"sampling agrees with the exact sum ({name}): {z}", max(abs(v) for r in z for v in r) < 4.2)
        if len(ch.g0) == 1:
            last = math.fsum(w for (x, h), w in joint[ch].items() if (h[2] ^ x ^ (x >> 1)) & 1)
            ok(f"the one-ancilla chain agrees with the exact joint ({name})", abs(3 * chain(ch, 3)["synd"] - 2 * chain(ch, 2)["synd"] - last) < 1e-12)
        if len(ch.g0) == 1 and ch.reset:
            ok("the scaled control has the case's average misread rate", abs(chain(c["scaled"], 3)["q"] - c["q"]) < 1e-12)
            ok("the round and parity control has it too", abs(chain(c["round_parity"], 3)["q"] - c["q"]) < 1e-12)
        if not ch.reset:
            ok("the scaled control has the case's average syndrome error", abs(chain(c["scaled"], 3)["synd"] - c["synd"]) < 1e-9)
    else:
        # stratified against plain sampling at the simulated parameters, d = 5
        arms, c = build_arms(PLAIN[name], 5, 5)
        A = run_stratified(5, 5, arms, c["time_weight"], [("case", "scaled", 0.01), ("case", "static", 0.01)], rng)
        B = run_stratified(5, 5, arms, c["time_weight"], [], rng, plain=12_000_000)
        z = [round(float((x - y) / math.hypot(math.sqrt(u), math.sqrt(v))), 2) for x, y, u, v in zip(A["P"], B["P"], np.diag(A["cov"]), np.diag(B["cov"]))]
        info = {"arms": A["names"], "stratified": [float(f"{v:.4g}") for v in A["P"]], "plain": [float(f"{v:.4g}") for v in B["P"]],
                "z": z, "shots": [A["shots"], B["shots"]]}
        ok(f"stratified and plain sampling agree: {z}", max(map(abs, z)) < 4)
    return which, n, info


# ---------------------------------------------------------------- output

INPUTS = {
    "p_data": {"value": P_DATA, "status": "set by hand"},
    "e0, e1": {"value": [E0, E1], "status": "set by hand, inside the per-qubit AS calibration ranges of E0 and E0R"},
    "distances and rounds": {"value": "d = 3, 5, 7 with d rounds; 21, 25 and 70 rounds where stated", "status": "set by hand"},
    "reference leakage and its sweep": {"value": "g0 = g1 = 5e-4, 10-round episodes, q2 0.99", "status": "set by hand; above the measured onset per 1.4 us step on 11 of 12 qubits"},
    "g0, g1, g_dn, q2 of the measured cases": {"status": "estimated from measured records, per chain step, except g_dn of the eigenstate run (assumed)",
                                               "source": RATE_SOURCES},
    "g0 = g1 in the measured onset cases": {"status": "assumed; the onset averages over |0> and |1>. Where the two were counted separately, g1 is 3 to 30 "
                                                      "times g0, so these cases overstate the leak-in of a reset ancilla on such qubits"},
    "length of a code round": {"status": "assumed to equal one chain step, 1.4 or 5.4 us"},
    "m_neg, m_pos": {"value": [0.002, 0.004], "status": "set by hand; a hypothetical readout memory, not a measured one"},
}
ASSUMPTIONS = [
    "A leaked ancilla does not disturb its data qubits, and data qubits do not leak. Neither was measured; disturbance would raise the penalty.",
    "The hypothetical readout memory survives an ancilla reset. The runs had no resets, so this was not measured.",
    "An ancilla reset does not return a leaked ancilla and has no error of its own.",
    "A misread leaves the ancilla state in place. Decay of |1> during the readout, which the runs show, is not modeled; it matters without reset.",
    "All ancillas of a code have the same leakage parameters, except in the case with six different qubits.",
    "No two-qubit gate errors, no crosstalk, and a perfect final data readout.",
    "Leak-in rates come from single-qubit chains without two-qubit gates and include leak-in by the single-qubit pulses.",
    "The leak-aware graph is given the true g0, episode length, q2 and static misread rate of the simulation.",
]


def summarize(cases: dict, rates: list) -> dict:
    """Range of the d = 7 leakage ratios over the measured qubits, for each kind of rate and round length."""
    out = {}
    for g, rows in cases.items():
        if not g.startswith("measured") or "mixed code" in g:
            continue
        for key in ("ratio_to_scaled", "ratio_to_round_parity", "ratio_to_static", "leak_aware_to_scaled"):
            v = {n: r[key][0] for n, r in rows.items() if key in r}
            if v:
                out.setdefault(g, {})[key] = {"min": [min(v.values()), min(v, key=v.get)], "median": float(f"{np.median(list(v.values())):.4g}"),
                                              "max": [max(v.values()), max(v, key=v.get)], "qubits": len(v)}
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)
    for step in (SHORT, LONG):
        sel = [q for q in rates if q["kind"] == "onset" and q["round"] == step]
        for tail in ("", ", 70 rounds"):
            y = rank([cases[f"measured onset, {step}{tail}"][label(q)]["ratio_to_scaled"][0] for q in sel])
            out.setdefault("rank correlation of ratio_to_scaled with", {})[step + (tail or ", 7 rounds")] = {
                n: float(f"{np.corrcoef(rank([q[k] for q in sel]), y)[0, 1]:.2f}") for n, k in (("onset", "g0"), ("return", "g_dn"), ("q2", "q2"))}
    return out


def run(output: str | None, processes: int) -> int:
    import pymatching

    t0 = time.time()
    rates = measured_rates()
    order = jobs(rates)
    assert len({j[:2] + j[3:5] for j in order}) == len(order), "every job has its own name and seed"
    slow = lambda j: j[4] * (4 if j[3] == 7 else 1) * (2 if j[2].memory else 1) * (0 if j[3] == 3 else 1)
    done, checks, info = {}, 0, {}
    with Pool(processes) as pool:
        for which, n, d in pool.imap_unordered(self_check, CHECKS, chunksize=1):
            checks += n
            info[which] = d
            print(f"check {which}: {n} passed {d}", flush=True)
        print(f"self-checks done after {time.time() - t0:.0f} s", flush=True)
        for group, name, row, sec in pool.imap_unordered(run_case, sorted(order, key=slow, reverse=True), chunksize=1):
            done[(group, name, row["d"], row["rounds"])] = row
            print(f"{sec:6.1f} s  {group} | {name} | d={row['d']} T={row['rounds']}: scaled {row['ratio_to_scaled']} "
                  f"round_parity {row.get('ratio_to_round_parity')} static {row['ratio_to_static']} aware {row.get('leak_aware_to_scaled')} "
                  f"shots {row.get('shots')}", flush=True)
    cases = {}
    for group, name, _ch, d, T, _opt in order:                  # fixed order, independent of completion
        cases.setdefault(group, {}).setdefault(name, {})[str(d)] = done[(group, name, d, T)]
    cases = {g: {n: (r if len(r) > 1 else next(iter(r.values()))) for n, r in rows.items()} for g, rows in cases.items()}
    table = cases["table"]
    pick = lambda key: {n: {d: r[key] for d, r in rows.items()} for n, rows in table.items()}
    static = {d: r["logical_error"]["case"] for d, r in cases["static"]["static errors only"].items()}
    checks += 1
    if not static["3"][0] > static["5"][0] > static["7"][0]:
        raise AssertionError("the static logical error falls with distance")
    out = {
        "status": "PASS", "checks": checks,
        "note": "Simulation of a bit-flip repetition code; nothing here is experimental data. See the module docstring for the model.",
        "memory_cases": "Sensitivity test of a hypothetical readout memory of a size set by hand. The equator covariance is not read as readout "
                        "memory, so these cases do not follow from a measured memory.",
        "inputs": INPUTS, "assumptions": ASSUMPTIONS,
        "leak_aware_graph": "One static matching graph for all shots, given the true simulation parameters; wrong parameters are tested by a factor of 2.",
        "value_format": "[value, 1 standard error]; error 0 marks an exact sum",
        "settings": {"p_data": P_DATA, "e0": E0, "e1": E1, "seed": SEED, "numpy": np.__version__, "pymatching": pymatching.__version__},
        "decoder_correction": {
            "problem": "Up to 18 December 2026 the decoder graph had d data edges in the final detector layer, where no data flip can occur.",
            **{k: float(f"{v:.6g}") for k, v in info[("graph", "")].items()}},
        "self_checks": {f"{a}: {b}": info[(a, b)] for a, b in CHECKS if a != "graph"},
        "static_logical_error": static,
        "ratio_to_scaled": pick("ratio_to_scaled"), "ratio_to_round_parity": pick("ratio_to_round_parity"), "ratio_to_static": pick("ratio_to_static"),
        "measured_rates": rates, "measured_summary": summarize(cases, rates),
        "cases": cases,
    }
    print(f"PASS: {checks} checks, {time.time() - t0:.0f} s")
    if output:
        with open(output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output")
    ap.add_argument("--processes", type=int, default=4)
    args = ap.parse_args()
    try:
        return run(args.output, args.processes)
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
