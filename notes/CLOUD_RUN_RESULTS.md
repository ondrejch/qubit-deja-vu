# Cloud run results: ibm_kingston and ibm_fez, October and November 2026

This note gives the results of all runs in `data/cloudrun/`. Each run directory holds the settings, the submission record and the machine-generated `report.json`; the raw outcomes are listed in `data/SHA256SUMS`. Every design and its decision rules were committed before the data they apply to (`PREREGISTRATION.md`). Analyses chosen after seeing data are labeled exploratory, and Section 15 lists where the analysis used here differs from the pre-registered one.

The results on hidden variables bound the theory note's two completions of the Donadi-Hossenfelder rule for these processors and readouts at the stated gaps. They are not a test of superdeterminism in general, of Hossenfelder's 2025 model, or of any proposal by Donadi or Hossenfelder.

The main findings are:

1. **Leakage** produces a covariance that spans the whole shot. Removing leak-tagged blocks takes it from 0.0011 to 0.0065 per ibm_kingston qubit to 0.0003 ± 0.0002 pooled (Sections 4, 6 and 7). Leak onsets rise with idle time on eight of twelve qubits (Section 14.3, exploratory).
2. **An error of the two-pulse step** before each readout produces a lag-1 covariance of up to 9e-3, of either sign, for readouts of equal superpositions (Sections 7 to 11). It depends on the relative phase of the two pulses (Section 14, exploratory). Its cause is not established.
3. **Readouts of |0> and |1>** show no memory of the previous report on eight ibm_fez qubits. The 3-sigma limits with systematics are 1.4e-3 for |0> and 0.9e-3 for |1> (Section 13, exploratory).
4. **The hidden-variable completions** show no signal: `w1 w2 < 5.3e-4` and `w_D < 5.0e-3` at a 1.44 µs gap, at five standard errors (Section 3).

Conventions: outcomes are x = +1 for "0" and x = -1 for "1", covariances are dimensionless, and uncertainties are one standard error. Conditions are named as in the design notes: A, B and T conditions on ibm_kingston; F0, G0, G1, E0, E0R and AH on ibm_fez. The equator covariance D is the neighbor covariance of balanced readouts, and "clean" means that leak-tagged blocks are removed.

## 1. Pilot and main run on ibm_kingston, 15 October 2026

| Job | IBM job IDs | Contents | QPU time charged |
|---|---|---|---|
| Pilot | db8hu45ckpjs73b11df0 | P0 probe chain (64 sets x 300 shots), C2 phase check, amplitude check | 12 s |
| Main | db8ivc5ckpjs73b13pn0, db8ivcdckpjs73b13png, db8ivcheukqs73aqn8p0, db8ivcpeukqs73aqn8q0, db8ive5ckpjs73b13psg | C2 and amplitude check; A0; A1; A2; B0 (two halves of 657 sets) | 6 + 65 + 64 + 63 + 190 = 388 s |

Six qubits ran in parallel: 21, 154, 11, 149, 109 and 89. They were chosen by the builder's pre-set rule from the calibration of 15 October 2026, 14:17 EDT, which listed readout errors of 0.26% to 0.32% and T1 of 137 to 366 µs. `measure_2` took 1.38 µs, so consecutive readouts were 1.44, 5.44 and 41.4 µs apart in A0, A1 and A2. Each main condition received 400 shots per parameter set: A0 438 sets, A1 251, A2 164, B0 1314, C2 32.

The main run was a batch of five jobs, because IBM rejects a single job whose parts differ very much in size. Conditions therefore ran back to back instead of interleaved shot by shot, and B0 was split into two parts and rejoined when saved. Neither changes the planned statistics.

## 2. Calibration checks

1. **Pulse amplitude.** The fitted `sx` amplitude errors are -0.13% to +0.47%. The amplitude term subtracted from `d_lag1` is at most 5.9e-5, against standard errors of 3e-4 per qubit in A0.
2. **Phase generation.** C2 shows no harmonic above order 2 (largest `sqrt(chi^2)` 1.89, threshold 5).
3. **Readout repeatability.** For probe steps that repeat the previous state, the mean product of the two readouts is 0.977 to 0.982 on four qubits, 0.947 on qubit 149 and 0.936 on qubit 154. Calibration readout errors do not predict this spread.

## 3. Primary statistics of the main run

The table gives pooled values with five-sigma upper limits (value + 5 SE). `Q_fix` bounds `w1 w2 = s_m^2 exp(-2 gap/tau)` for the qubit-anchored completion; `D_fix` is the neighbor covariance minus the amplitude term. Leakage is not removed.

| Condition | Gap | `Q_fix` | Upper limit | `D_fix` | Upper limit |
|---|---|---|---|---|---|
| A0 | 1.44 µs | -0.00009 ± 0.00012 | 5.3e-4 | 0.0044 ± 0.0001 | 5.1e-3 |
| A1 | 5.44 µs | -0.00002 ± 0.00016 | 8.0e-4 | 0.0042 ± 0.0002 | 5.0e-3 |
| A2 | 41.4 µs | 0.00032 ± 0.00043 | 2.4e-3 | 0.0029 ± 0.0004 | 4.9e-3 |

The B0 shape fits, pooled, with five-sigma upper limits in parentheses:

| Background | `w_D` | `w_Q` |
|---|---|---|
| Harmonics up to order 2 | -0.0024 ± 0.0009 (2.1e-3) | -0.0004 ± 0.0005 (1.9e-3) |
| Harmonics up to order 4 | -0.0049 ± 0.0020 (5.0e-3) | 0.0043 ± 0.0038 (2.3e-2) |

Each qubit has its own harmonic background in these fits (Section 15, item 1). Several features are noteworthy:

1. **Qubit-anchored completion: null.** Both `Q_fix` and `w_Q` are consistent with zero at every gap and on every qubit; no `Q_fix` value per qubit exceeds 2 standard errors. The limits are `w1 w2 < 5.3e-4` at a 1.44 µs gap and `< 2.4e-3` at 41.4 µs. Equivalently, `s_m < 0.023` per readout when `tau` is much longer than the gap.
2. **Detector-anchored completion: no cusp.** The fixed-angle statistic `D_fix` exceeds five standard errors at all three gaps, which decision rule 3 assigns to a conventional source unless the shape fit shows a cusp. It shows none. A detector-anchored persistence gives `w_D >= 0`; the order-4 fit bounds it at `w_D < 5.0e-3` for a 1.44 µs gap.
3. **The order-4 limit is the one to quote.** The pooled `w_D` is negative by 2.7 standard errors at order 2 and by 2.5 at order 4. No completion can produce a negative value, and neither value reaches three standard errors. Harmonics above order 2 are allowed when the readout is not diagonal in the energy levels (Proposition 2's bound of 4 for a qubit with one leakage level).
4. **No covariance between qubits.** Covariances between qubits read in parallel are consistent with zero (largest |z| 2.0 over 15 pairs, two lags and three conditions). The exploratory covariance between consecutive executions is also consistent with zero.

## 4. The lag spectrum (exploratory)

The numbers come from `analysis/cloud_run_diagnostics.py` and `analysis/cloud_run_main_recheck.py`.

1. **The covariance spans the whole shot.** On most qubits it is about as large at lags 2 to 8 as at lag 1. For qubit 149 in A0 it is 0.0078 at lag 1 and 0.0076 to 0.0086 at lags 2 to 8, where a one-step process would give about 6e-5 at lag 2. This plateau is the leakage background. It grows by a factor of 3.4 ± 0.2 from the first to the last quarter of an A0 shot.
2. **The plateau decays over about 90 µs,** as the fall of the covariance between lags 2 to 3 and 7 to 8 at the 5.44 and 41.4 µs periods shows.
3. **Long runs of "1" are in excess, long runs of "0" are not.** The share of A0 shots with at least ten consecutive "1" exceeds the exact expectation over all within-shot orderings by 0.52 ± 0.02 percentage points, pooled; for "0" the excess is 0.01 ± 0.02. A detector-anchored hidden variable would produce runs of both values equally.
4. **Two qubits depart from the plateau at lag 1,** by -0.0075 ± 0.0003 on qubit 11 and +0.0067 ± 0.0004 on qubit 109. This is the pulse-step error of Section 14.

## 5. QPU time

The October runs on the free plan were charged 12 s (pilot), 388 s (main), 178 s (follow-up) and 15 s (F0), and the paid ibm_fez repeat 58 s. The November runs were charged 415 s (E0), 136 s (E0R) and 32 s (AH). The archive also holds the submission records of two jobs that returned no data: a first main submission that IBM rejected (`submit_attempt1.log`, 2 s) and a first submission of the paid repeat that IBM cancelled at the instance's cost limit (`2026-10-15_fezrepeat/`, 58 s).

## 6. Leakage model (exploratory)

The model code is `analysis/cloud_run_leakage.py`, with output `data/cloudrun/2026-10-15_main/leakage_exploratory.json`. The flip-step counts come from B0 probe steps with `|phi| < 0.15`.

1. **Failed flips cluster after runs of "1".** A flip step should turn the previous outcome x into -x. After five consecutive "1" readings, a "1, 1" failure occurs in 5% to 24% of cases, against 1.6% to 5.6% after a single "1". A state that reads "1" and ignores the pulses persists over several readouts. Failures "1, 1" also outnumber "0, 0" on every qubit, but a large part of that excess on five qubits remains when the readout before the pair was "0", so it is not all leakage.
2. **A three-level model fits the 1.44 µs gap.** The model adds a leaked level to quantum mechanics, with no hidden variable: the level reads "1", is entered during readouts and decays back to |1>. Fitted by maximum likelihood to the first 400 parameter sets and 200 shots of B0 (5.1e6 records per qubit, about 15% of the chain), it gives leak-in probabilities of 5.3e-5 to 1.8e-3 per readout and leaked lifetimes of 53 to 107 µs. On qubit 154 the leaked level reads "1" only 74% of the time. On one synthetic chain of the same size, the fit returns five of the six parameters within 5% and the smaller leak-in probability within 26% (`analysis/cloud_run_leakage_recovery.json`). It reproduces the A0 covariance at lags 2 to 8 on every qubit, with mean differences between -0.0004 and 0.0008.
3. **The model is incomplete at longer gaps.** It under-predicts the lag-2 to lag-8 covariance by 0.0006 to 0.0027 at 5.44 µs and by 0.0003 to 0.0016 at 41.4 µs, on every qubit. Leakage therefore depends less on the number of readouts than a model of leakage caused only by readouts allows.
4. **Two qubits show lag-1 effects beyond the model:** -0.0080 ± 0.0004 on qubit 11 and +0.0070 ± 0.0004 on qubit 109 at 1.44 µs. Neither shows a cusp in the shape fit, so both are conventional; Section 14 identifies them as the pulse-step error.

## 7. Leak-tagged follow-up on ibm_kingston, 15 October 2026

The design is `notes/CLOUD_RUN_FOLLOWUP_DESIGN.md`. Four jobs ran on the same six qubits:

| Job | IBM job ID | QPU time charged |
|---|---|---|
| C2 and amplitude check | db8kv89eukqs73aqqp9g | 6 s |
| T0 (record period 1.444 µs) | db8kv8gb3g5c73egg7sg | 65 s |
| T1 (5.444 µs) | db8kv8ob3g5c73egg7u0 | 64 s |
| T2 (41.444 µs) | db8kv91eukqs73aqqpbg | 43 s |

Amplitude terms were at most 4.7e-5, and the phase check was clean (largest `sqrt(chi^2)` 2.31). The pre-registered statistics give the following:

1. **S1: tagging removes the shot-wide background.** The pooled clean cross-block covariance is 0.0003 ± 0.0002 at both 1.44 and 5.44 µs. Without selection, the same statistic is 0.0011 to 0.0065 per qubit at 1.44 µs. At 41.4 µs, consecutive blocks are 249 µs apart and carry no background even without selection, so that gap does not test S1. By decision rule 1, the background is attributed to leakage as tagged.
2. **S2: clean neighbor covariance per qubit.**

   | Physical qubit | 1.44 µs | 5.44 µs | 41.4 µs |
   |---|---|---|---|
   | 21 | +0.0007 ± 0.0004 (limit 2.8e-3) | +0.0014 ± 0.0006 (4.2e-3) | -0.0010 ± 0.0019 (8.3e-3) |
   | 154 | -0.0027 ± 0.0004 (flagged) | -0.0012 ± 0.0006 (1.8e-3) | -0.0025 ± 0.0019 (7.0e-3) |
   | 11 | -0.0085 ± 0.0004 (flagged) | -0.0074 ± 0.0006 (flagged) | -0.0030 ± 0.0019 (6.3e-3) |
   | 149 | -0.0017 ± 0.0004 (-3.9 sigma) | -0.0013 ± 0.0006 (1.7e-3) | +0.0018 ± 0.0020 (1.2e-2) |
   | 109 | +0.0060 ± 0.0004 (flagged) | +0.0065 ± 0.0006 (flagged) | +0.0125 ± 0.0020 (flagged) |
   | 89 | -0.0001 ± 0.0004 (2.1e-3) | +0.0007 ± 0.0006 (3.6e-3) | +0.0036 ± 0.0019 (1.3e-2) |

   Values in parentheses are five-sigma upper limits for qubits within five standard errors of zero, except qubit 149 at 1.44 µs, where the parenthesis gives the significance. At 41.4 µs, 11% to 19% of checks follow neither the normal nor the leaked pattern (1.1% to 4.3% at 1.44 µs), so leaked blocks that lose a "1" to T1 decay can pass as clean. The rise of qubit 109 at 41.4 µs is not established: the main run at the same period, without leak removal, gives +0.0062 ± 0.0011. What remains after tagging is the pulse-step error of Section 14.
3. **S3: no structure within blocks.** Clean lag-2 and lag-3 covariances are within 0.0016 of zero at 1.44 µs on every qubit.
4. **S4: the leaked-check fraction** is 0.13% to 1.22% of checks and changes by factors of 0.59 to 1.28 from T0 to T1, where the readout rate falls by a factor of 3.8. By the pre-registered rule this reads as leakage that follows elapsed time. False flags and the buildup of leakage within a shot both enter that fraction, so the onsets of Section 14.3 are the better measure; they show a part that grows with idle time and a part that does not. At 41.4 µs relaxation during the delays dominates the flags, and they are not interpretable.

What follows for the completions:

1. **Detector-anchored completion.** On qubits 21 and 89, the clean neighbor covariance at 1.44 µs is consistent with zero, and five-sigma limits of `w_D < 2.8e-3` and `< 2.1e-3` follow for those readouts. At 5.44 µs, qubits 21, 154, 149 and 89 give limits of 1.6e-3 to 4.2e-3. These fixed-angle limits assume that conventional lag-1 contributions on a qubit are not negative. Qubits 11, 154 and 149 show that negative contributions occur on this device, so the shape-fit limit of Section 3 (`w_D < 5.0e-3`, pooled) is the one that needs no such assumption.
2. **Qubit-anchored completion.** The follow-up was not designed to test it, and the main-run limits stand.

## 8. Leak-tagged condition F0 on ibm_fez, 15 October 2026

The design is Section 9 of `notes/CLOUD_RUN_FOLLOWUP_DESIGN.md`. Job db8pactckpjs73b1f6m0 was charged 15 s. F0 is the T0 chain with a 1.39 µs record period, 88 sets x 400 shots, on qubits 124, 26, 86, 144, 2 and 6, chosen by the builder's rule from the 22:46 EDT calibration. Amplitude terms are at most 7.6e-5.

1. **S1: tagging removes the shot-wide background here too.** Without selection, the cross-block covariance is 0.0016 to 0.0031 on qubits 124, 26, 144 and 6, and near zero on 86 and 2. After removing leak-tagged blocks, the pooled value is -0.0003 ± 0.0004.
2. **S4: leakage is milder than on ibm_kingston.** Leaked checks are 0.12% to 0.65% of checks, against 0.15% to 1.22% on ibm_kingston at the same spacing.
3. **S2: the clean neighbor covariance is positive on qubits 124, 144 and 6** (table in Section 9), at 3.8, 4.0 and more than 5 standard errors. The pooled value is +0.0017 ± 0.0004.

## 9. Repeat of F0 at two spacings on ibm_fez, 15 October 2026

The design is Section 10 of `notes/CLOUD_RUN_FOLLOWUP_DESIGN.md`. Job db8pnu8b3g5c73egp3l0 ran on the F0 qubits on the author's pay-as-you-go instance and was charged 58 s. The records are in `data/cloudrun/2026-10-15_fezrepeat_rerun/`. All values are clean neighbor covariances.

| Physical qubit | F0, 1.39 µs | G0, 1.39 µs | G1, 5.39 µs |
|---|---|---|---|
| 124 | +0.0036 ± 0.0009 | +0.0041 ± 0.0006 (flagged) | +0.0056 ± 0.0009 (flagged) |
| 26 | +0.0001 ± 0.0010 | -0.0007 ± 0.0006 | +0.0015 ± 0.0009 |
| 86 | -0.0008 ± 0.0009 | -0.0009 ± 0.0006 | +0.0005 ± 0.0009 |
| 144 | +0.0038 ± 0.0010 | +0.0054 ± 0.0006 (flagged) | +0.0042 ± 0.0009 |
| 2 | -0.0017 ± 0.0009 | -0.0029 ± 0.0006 | -0.0023 ± 0.0008 |
| 6 | +0.0051 ± 0.0009 (flagged) | +0.0051 ± 0.0006 (flagged) | +0.0057 ± 0.0009 (flagged) |

1. **Reproducible.** On every qubit, G0 agrees with F0 within 1.43 combined standard errors. The positive covariance on qubits 124, 144 and 6 is confirmed at 6.4, 8.5 and 8.2 standard errors. Qubit 2 is negative at -4.6 standard errors in G0.
2. **Level with spacing.** From G0 to G1 the six qubits change by +1.39, +2.03, +1.31, -1.18, +0.58 and +0.56 combined standard errors (qubits 124, 26, 86, 144, 2 and 6), and none rises by the threshold of three fixed in advance. A pulse-step error is level by construction, because the added delay precedes both pulses. The rule fixed in advance does not exclude the detector-anchored completion on any of these qubits; the November chains exclude it as the whole carrier (Section 14.2).
3. **S1 and S4.** The clean cross-block covariance is consistent with zero at both spacings (-0.0003 ± 0.0002 and +0.0003 ± 0.0003). Leaked checks are 0.18% to 0.74% at both spacings, and their ratio G1 to G0 is 0.99 to 1.87 per qubit before false flags are removed (Section 14.3).

## 10. Eigenstate run E0 on ibm_fez, 19 November 2026

E0 adds a repeat step R and a flip step P after each leak check, so that equator readouts and readouts of |0> and |1> come from the same shots. The records and report are in `data/cloudrun/2026-11-19_eig/`.

The run was submitted at 12:33 EST as one batch of nine jobs:

| Job | IBM job IDs | Contents | QPU time charged |
|---|---|---|---|
| Checks | dbvj5tg13mdc73dfeok0 | C2 phase check (40 sets), amplitude check | 7 s |
| AS | dbvj5tol0c4s739lqkj0 | assignment calibration, 199 sets | 23 s |
| E0, seven parts | dbvj5u813mdc73dfeol0, dbvj5ugl0c4s739lqkkg, dbvj5uo13mdc73dfeon0, dbvj5v9cn7vc73eh12gg, dbvj5vgl0c4s739lqkm0, dbvj5vol0c4s739lqkn0, dbvj609cn7vc73eh12i0 | 2572 sets of the 72-record chain, rejoined when saved | 7 x 55 = 385 s |

Every condition ran 400 shots per set. Eight qubits ran in parallel, 576 mid-circuit readouts per shot. Qubits 124, 144 and 6 are the controls, positive in October. The builder's rule picked the five fresh qubits 50, 23, 59, 114 and 132 from the calibration at submission, which listed readout errors of 0.27% to 0.40% and T1 of 94 to 211 µs. `measure_2` took 1.34 µs and the record period was 1.39 µs, as in F0 and G0.

The clean equator covariance (all values ± 0.0002) is:

| Physical qubit | 124 | 144 | 6 | 50 | 23 | 59 | 114 | 132 |
|---|---|---|---|---|---|---|---|---|
| Clean B lag-1 | +0.0035 | +0.0052 | +0.0051 | -0.0013 | 0.0000 | +0.0060 | -0.0001 | -0.0004 |

1. On the controls the equator values repeat the October G0 values five weeks later (+0.0041, +0.0054 and +0.0051 ± 0.0006).
2. The in-run assignment errors from AS are e0 = 0.12% to 0.67% and e1 = 0.34% to 1.16%. Leaked checks are 0.17% to 1.56% (qubit 23 highest), and 92.5% to 95.9% of blocks are clean.
3. The repeat fidelities on the clean mask are 0.9846 to 0.9933 and the flip fidelities 0.9797 to 0.9910. Section 13 gives what the eigenstate readouts show about memory.
4. The amplitude terms are at most 3.3e-5, and the phase check's largest harmonic above order 2 is 2.42 (flag at 5).

## 11. Repeat of E0 (E0R) on ibm_fez, 19 November 2026

The run used the same eight qubits and chain, with 400 shots per set. It was submitted at 13:37 EST as four jobs and charged 136 s. The records are in `data/cloudrun/2026-11-19_eigrepeat/`.

| Job | IBM job ID | Contents | QPU time charged |
|---|---|---|---|
| Checks | dbvk3r9cn7vc73eh2m6g | C2 phase check, amplitude check | 7 s |
| AS | dbvk3rhcn7vc73eh2m7g | assignment calibration, 199 sets | 23 s |
| E0, two parts | dbvk3rsii22c73cki5s0, dbvk3s813mdc73dfgcpg | 700 sets of the 72-record chain | 2 x 53 = 106 s |

1. The equator covariance repeats E0: +0.0038, +0.0055 and +0.0055 on qubits 124, 144 and 6, +0.0058 on qubit 59, and within 0.0012 of zero on the other qubits.
2. Leaked checks are highest on qubits 23 and 59 (1.83% and 1.22%).
3. The amplitude terms are at most 6.6e-5. The phase check's largest harmonic above order 2 is 3.53 (flag at 5).

## 12. Heralded assignment calibration (AH) on ibm_fez, 19 November 2026

Two jobs ran on the same eight qubits, about 5 hours after E0R: dbvoeqthdvas73bie880 (AH, 138 sets, 17 s) and dbvoeqthdvas73bie890 (AS, 119 sets, 15 s), 400 shots each. AH reads each qubit twice per shot, and the first readout, in |0>, heralds the second. Numbers come from `report.json` and from `herald_reading.json`, written by `analysis/cloud_run_herald.py --evaluate`.

The pre-registered comparison is between AS and the second readout of shots whose herald read "0". The pooled `d1 = e1_AS - e1_H` is +0.16 ± 0.03 percentage points (6.1 standard errors). The pooled `d1 - d0` is +0.08 ± 0.03 points (2.5 standard errors, under the threshold of 3), which is consistent with an initialization population alone. Per qubit, in percentage points:

| Physical qubit | d0 = e0_AS - e0_H | d1 = e1_AS - e1_H | d1 - d0 | Herald reads "1" |
|---|---|---|---|---|
| 124 | +0.06 ± 0.03 | +0.19 ± 0.07 | +0.13 ± 0.08 | 0.15% |
| 144 | -0.11 ± 0.07 | -0.04 ± 0.07 | +0.08 ± 0.10 | 0.70% |
| 6 | +0.08 ± 0.04 | +0.95 ± 0.08 | +0.86 ± 0.09 | 0.21% |
| 50 | +0.12 ± 0.04 | +0.11 ± 0.05 | -0.02 ± 0.06 | 0.29% |
| 23 | +0.06 ± 0.08 | -0.08 ± 0.08 | -0.14 ± 0.11 | 0.70% |
| 59 | +0.32 ± 0.07 | +0.17 ± 0.09 | -0.14 ± 0.11 | 0.66% |
| 114 | +0.01 ± 0.06 | +0.02 ± 0.09 | +0.01 ± 0.11 | 0.37% |
| 132 | +0.09 ± 0.04 | -0.02 ± 0.07 | -0.11 ± 0.08 | 0.21% |

An exploratory decomposition shows that the pooled difference combines two effects, the removal of an initial excited population and a drift between jobs:

1. **Heralding lowers e0 and e1 alike.** Within the same AH shots, selecting on the herald lowers both by 0.14 ± 0.01 points, as removing an excited population left after initialization would.
2. **The rest is a change between two jobs.** Of qubit 6's 0.95 points, the herald accounts for 0.16 ± 0.03 and a difference between AS and the unselected AH readout of the same session for 0.79 ± 0.09.
3. **First-readout calibrations drift within hours.** Between E0R and AH, the AS e1 changed by -0.48, +0.93 and -0.79 points on qubits 144, 6 and 114 (6 to 11 standard errors).

For error models, assignment errors should be calibrated in the same session as the circuit, after a heralding readout where 0.1-point errors matter.

## 13. Eigenstate readouts show no memory (exploratory)

### 13.1 Method

The analysis (`analysis/cloud_run_eig_instrument.py`) was chosen after the E0, E0R and AH data. Its model, synthetic tests and reading rule were committed before it was applied to the records. Outputs are `instrument_reading.json` and `instrument_derived.json` in each run directory.

- Data: per block, the 32 outcome patterns of the five eigenstate-linked records (x = record 3, F1, F2, R, P), on two masks that use only the neighboring blocks' checks: prev (previous check normal) and prev_next (previous and next checks normal). The block's own records are not selected.
- Model: a memoryless readout instrument on the populations of |0>, |1> and a leaked level. For input |s> a readout reports wrong and leaves the state (e_s), or reports wrong and moves to the other level (d_s, separately at the flip steps and at R; decay during the readout or a pulse error). Leak-in g_s, leaked readout q2, leak return fixed at 0.015 per step, free joint distribution after x, and on prev_next a free weight for blocks that end leaked.
- Memory: m_s = e_s after a reported "1" minus e_s after a reported "0". m0 > 0 biases toward repeating a "1", m1 > 0 toward switching from it.
- Gauge: a level change just before a readout and one during it give the same patterns, so all transitions between reports go into d_s; m_s, e_s and the total misread of a fresh |1> do not depend on this.
- Errors: each standard error is the larger of two estimates. One comes from the curvature of the likelihood (the Fisher information) and treats every block as independent. The other splits the parameter sets, in run order, into 16 consecutive groups, refits 16 times with one group left out each time, and takes the spread of the refitted values (a jackknife); because each group covers one stretch of the run, it also includes drift during the run. Reading rule: |m_s| beyond 3 standard errors on both masks with one sign.
- Synthetic tests (`analysis/cloud_run_eig_instrument_selftest.json`, 240,000 shots each): no memory read on two memoryless chains with decay during the readout (|m_s| < 1e-4); injected m1 = 3e-3 recovered as (2.94 ± 0.10)e-3 and (2.99 ± 0.12)e-3; m0 = +2e-3 with m1 = -1.5e-3 recovered within 5e-5.

### 13.2 Results

The table uses the prev_next mask. The memory terms m are in units of 1e-4 with statistical errors. Delta e1 is the in-chain misread of a fresh |1> minus the run's AS e1, in percentage points.

| Qubit | Run | Equator D_clean | m1 | m0 | Delta e1 |
|---|---|---|---|---|---|
| 124 (control) | E0 | +0.0035 ± 0.0002 | +0.2 ± 0.2 | +0.1 ± 0.1 | -0.04 ± 0.04 |
| | E0R | +0.0038 ± 0.0004 | -0.1 ± 0.3 | 0.0 ± 0.5 | -0.09 ± 0.05 |
| 144 (control) | E0 | +0.0052 ± 0.0002 | -1.0 ± 0.7 | -0.5 ± 0.4 | +0.09 ± 0.05 |
| | E0R | +0.0055 ± 0.0004 | +1.1 ± 1.2 | 0.0 ± 0.9 | +0.04 ± 0.06 |
| 6 (control) | E0 | +0.0051 ± 0.0002 | +0.5 ± 0.1 | 0.0 ± 0.6 | -0.05 ± 0.03 |
| | E0R | +0.0055 ± 0.0004 | +0.8 ± 0.2 | +0.4 ± 0.2 | -0.03 ± 0.03 |
| 50 | E0 | -0.0013 ± 0.0002 | +0.3 ± 0.1 | -0.3 ± 0.2 | 0.00 ± 0.03 |
| | E0R | -0.0012 ± 0.0004 | +0.4 ± 0.1 | -0.1 ± 0.8 | -0.03 ± 0.03 |
| 23 | E0 | 0.0000 ± 0.0002 | -2.0 ± 0.4 | +1.7 ± 0.5 | +0.07 ± 0.04 |
| | E0R | -0.0003 ± 0.0004 | -2.8 ± 0.9 | +0.4 ± 0.8 | +0.15 ± 0.05 |
| 59 | E0 | +0.0060 ± 0.0002 | -0.3 ± 0.5 | -0.4 ± 0.4 | -0.23 ± 0.05 |
| | E0R | +0.0058 ± 0.0004 | -2.0 ± 0.9 | -1.1 ± 0.8 | +0.02 ± 0.05 |
| 114 | E0 | -0.0001 ± 0.0002 | -1.0 ± 0.8 | 0.0 ± 0.6 | +0.15 ± 0.05 |
| | E0R | +0.0001 ± 0.0004 | -1.2 ± 1.2 | -0.8 ± 1.0 | -0.18 ± 0.07 |
| 132 | E0 | -0.0003 ± 0.0002 | +0.6 ± 0.1 | -0.4 ± 0.4 | -0.13 ± 0.04 |
| | E0R | 0.0000 ± 0.0004 | +0.1 ± 0.1 | -0.6 ± 0.8 | -0.12 ± 0.04 |

1. **All fitted one-step terms are below 3e-4 in magnitude.** The largest is m1 = (-2.8 ± 0.9)e-4 on qubit 23 in E0R. The reading rule flags six of the 32 values, where simulations of the fit give 0.5 by chance, so the statistical errors alone are too small. On qubit 6, m1 = +0.6e-4 remains at 4.2 standard errors with both runs combined; it is not read as memory, because a difference between repeat and flip steps would look the same.
2. **With systematics, the 3-sigma limits are 1.4e-3 for |0> and 0.9e-3 for |1>,** both set by qubit 23. On the other qubits they are at most 1.2e-3 and 7.3e-4. Each limit adds the fitted magnitude, three standard errors scaled for the misfit, and the largest shift among model variants and masks (`analysis/cloud_run_eig_systematics.json`). This rule was chosen after the data. The statistical limits alone are below 5.5e-4.
3. **The equator covariance has no counterpart here.** A readout that tends to repeat its report would give m0 - m1 = 2D. On qubits 124, 144, 6 and 59, |m0 - m1| is at most 1.1e-4, against 2D of 7.0e-3 to 1.2e-2.
4. **On four qubits nearly every misread of |1> changes the state.** On qubits 124, 6, 50 and 132 the share is at least 93%. Decay during the readout is 79% to 85% of the misreads on 124 and 132, 58% to 59% on 50 and about half on 6, with failed flips as most of the rest.
5. **T1 in the chain is 55 to 118 µs,** 0.45 to 0.84 of the calibration values, from a decay of 1.2% to 2.5% per period.
6. **First and in-chain readouts agree.** In-chain readouts of a fresh |1> match the run's AS to within 0.23 points, with either sign.
7. **The fit is incomplete on most qubits.** The deviances are 18 to 230 for 15 degrees of freedom, and the largest difference in a pattern frequency is 1.5e-4. The limits of item 2 include this misfit.

## 14. The equator covariance is an error of the pulse step (exploratory)

The outputs are `analysis/cloud_run_step_angle.json`, `analysis/cloud_run_leak_onset.json` and `analysis/qec_memory_impact.json`.

### 14.1 The argument

Let T(phi) be half the difference of the mean outcome after a "0" and after a "1"; an ideal chain gives T = -cos(phi). If each of the two pulses acts as one fixed linear map on the qubit and its environment, T contains only a constant, cos(phi) and sin(phi), whatever the readout or the environment remembers. A second harmonic therefore requires that a pulse's action depends on its phase relative to the other pulse, or coherence with a third level. An error of the form D sin^2(phi) has a cos(2 phi) coefficient of -D/2, is largest for equal superpositions, and vanishes for flips and repeats.

### 14.2 Evidence and limits

1. **The October angle scan contains the second harmonic.** The cos(2 phi) coefficients in B0 reach +0.0040 on qubit 11 and -0.0035 on qubit 109 (zero on all six qubits: chi^2 = 470 for 6). They follow -D_clean/2 from the separate run T0 with a slope of 1.03 ± 0.06. Orders 3 and 4 are consistent with zero. The one-step effect at the poles is below 0.001 on every qubit.
2. **On ibm_fez the equator and the poles disagree.** With fixed pulse maps, D equals the mean of the repeat and flip transfers. In E0 the difference is +0.0032, +0.0049, +0.0035 and +0.0052 on qubits 124, 144, 6 and 59 (14 to 22 standard errors) and -0.0020 on qubit 50 (9 standard errors). E0R repeats all five.
3. **Two forms of memory are excluded directly.** A readout that repeats or inverts its report would lose half its covariance on pairs whose second readout the flips verify; the measured loss, in units of that prediction, is 0.02 ± 0.06 on ibm_fez and -0.06 ± 0.12 on ibm_kingston. A persistence that acts only between two equator readouts predicts no covariance after a flip step; on qubits 124, 144, 6 and 59 it is +0.0049 ± 0.0002 after a flip and +0.0048 ± 0.0001 after a balanced step.

The limits of this reading are:

1. **The cause is not established.** A field of the first pulse that persists under the second is the leading candidate, and interference between closely spaced pulses is known on an IBM processor (Vezvaee et al., arXiv:2407.14782) and elsewhere (Hyyppä et al., arXiv:2402.17757). A scan of a gap between the two pulses would test it.
2. **On ibm_fez part of the covariance is also present at the poles,** 36% to 41% of D on qubit 6. Simulated leakage and relaxation explain only part of it. No angle scan was run on ibm_fez.
3. **The argument has assumptions.** It assumes pulses that do not depend on their absolute phase, and memory that acts linearly on the state.

For the completions, the covariance after a flip in item 3 bounds the detector-anchored one: as the whole carrier of the equator covariance on the four ibm_fez qubits, it is excluded. This holds for the construction of the theory note only and assumes that no conventional angle dependence cancels a persistence signal.

### 14.3 Leak onsets

A check can read "1, 1, 1" without leakage, through two relaxations or one misread flip. Such false flags are 3% to 47% of flagged checks at the short period in T0 and G0 and 7% to 69% at 5.4 µs. A likelihood fit that includes them gives the onset per step:

1. From the short to the 5.4 µs period the onset changes by factors of 0.89 to 3.4 per qubit, where leakage per step alone would give 1 and leakage in proportion to time 3.8 to 3.9.
2. It rises beyond 3 standard errors in two estimators on eight of the twelve October qubits, and on six of them also beyond the 14% scatter between runs. Qubit 144 passes in one of the two estimators, and qubits 154, 89 and 124 in neither.
3. Leaked states last 23 to 88 µs on average at the short period.
4. A qubit that ends one shot leaked starts the next one leaked with a pooled probability of 14.5% ± 0.6% in T0, 5.1% ± 0.7% in G0, 3.6% ± 0.1% in E0 and 7.4% ± 0.3% in E0R, so shots are not fully independent.

### 14.4 Repetition-code simulation

`analysis/qec_memory_impact.py` simulates a bit-flip repetition code with these error channels and compares each case with independent errors at the same average misread rate:

1. Leakage at the reference values multiplies the logical error rate by 7.4 ± 0.1 at d = 7, and by 2.9 to 16 across the variations of rate and episode length.
2. A readout memory of 0.4% changes it by at most 3% for d rounds with reset and by at most 9% in all cases simulated.
3. A decoder that knows the leakage rates lowers the reference factor to 0.87 at 7 rounds and 1.9 at 70.
4. The onsets measured per qubit give factors of 2.4 to 7.9 for a 1.4 µs round if leakage is equally likely from |0> and |1>, and 1.3 to 2.6 if most of it comes from |1>.

The model has no two-qubit gate errors and no leakage of data qubits.

## 15. Deviations from the pre-registered analysis

1. **Pooled shape fit (Section 3).** The fit gives each qubit its own harmonic background. The pre-registered script shares one background among qubits whose readout contrasts differ (cosine coefficients of 0.93 to 0.98), which biases the pooled `w_D`: on noiseless data with `w_D` = 0 it returns -0.0008 at order 2 and +0.0006 at order 4, where separate backgrounds return zero. On the records it gives `w_D` = -0.0032 ± 0.0009 (order 2) and -0.0043 ± 0.0020 (order 4, limit 5.6e-3), and `w_Q` = -0.0002 ± 0.0005 and 0.0043 ± 0.0038.
2. **Leakage against delay (Sections 7, 9 and 14.3).** The pre-registered comparison uses the raw fraction of leaked checks, which includes false flags that grow with the delay. The onset fit replaces it.
3. **Eigenstate estimator of E0 (Section 13).** The pre-registered reading compares repeat and flip fidelities with a simulated null that takes its assignment errors from AS. An AS e1 that is off by 0.2 to 0.5 points suffices to produce the deviations it returns (on four qubits in E0 and two in E0R), and AS drifts by more than that (Section 12). Its output is in each run's `report.json`.
4. **Eigenstate estimator of E0R (Section 13).** The pre-registered primary reading (`analysis/cloud_run_eig_drift.py`) infers the assignment errors from the chain, with a null in which |1> decays only after the readout has reported it. On memoryless synthetic chains with part of the decay early in the readout, it returns a negative memory term at 5.6 to 9.9 standard errors and a lower in-chain e1 (`analysis/cloud_run_eig_instrument_legacy.json`). On the records it returns a negative term on seven qubits and a positive one on qubit 6 in E0, with the same sign on seven of the eight in E0R (`drift_exploratory.json`, `inchain_reading.json`, `replication.json`). The secondary comparison of AH with E0R's in-chain e1 uses the same estimator and is not used.

The outputs of items 3 and 4 are not evidence of memory, and no result in this note uses them.
