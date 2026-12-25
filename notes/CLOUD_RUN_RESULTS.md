# Cloud run results: ibm_kingston and ibm_fez, October and November 2026

These are the first experimental data in the package. The records and machine-generated reports are in `data/cloudrun/2026-10-15_pilot/`, `data/cloudrun/2026-10-15_main/` and `data/cloudrun/2026-10-15_followup/`; this note summarizes `report.json` in each. Sections 1 to 5 cover the pilot and main run, Section 6 an exploratory leakage analysis, and Section 7 the leak-tagged follow-up. Sections 8 and 9 cover the ibm_fez add-on and paid repeat of the same day, Section 10 covers the eigenstate repeat/flip run on ibm_fez of 19 November 2026 (`data/cloudrun/2026-11-19_eig/`, design in `notes/CLOUD_RUN_NEXT_DESIGN.md`), Section 11 its pre-registered repeat of the same day (`data/cloudrun/2026-11-19_eigrepeat/`), Section 12 the heralded assignment calibration of the same evening (`data/cloudrun/2026-11-19_herald/`), and Section 13 the reanalysis of E0 and E0R of 20 November 2026, which withdraws the eigenstate readings of Sections 10.2, 10.5 and 11 and the in-chain offset they report. Section 14 (25 December 2026) replaces the reading of the equator covariance as readout memory: it is an error of the two-pulse step before each readout. Section 14 also corrects the leakage, eigenstate and repetition-code statements named there. Sections 1 to 13 are kept as the record of what was read at the time, with dated notes where a statement no longer holds. The design and analysis were committed before the runs (commit 85a36c6; `notes/CLOUD_RUN_DESIGN.md`). The results bound the theory note's two completions of the Donadi-Hossenfelder rule for this processor and readout at the stated gaps. They are not a test of superdeterminism in general, of Hossenfelder's 2025 model, or of any proposal by Donadi or Hossenfelder.

## 1. What ran

| Job | IBM job IDs | Contents | QPU time charged |
|---|---|---|---|
| Pilot | db8hu45ckpjs73b11df0 | P0 probe chain (64 sets x 300 shots), C2 phase check, amplitude check | 12 s |
| Main, first attempt | db8iioheukqs73aqmbc0 | all main conditions in one job; failed with IBM error 1520 before running | 2 s |
| Main | db8ivc5ckpjs73b13pn0, db8ivcdckpjs73b13png, db8ivcheukqs73aqn8p0, db8ivcpeukqs73aqn8q0, db8ive5ckpjs73b13psg | C2 and amplitude check; A0; A1; A2; B0 (two halves of 657 sets) | 6 + 65 + 64 + 63 + 190 = 388 s |

Six qubits ran in parallel: 21, 154, 11, 149, 109 and 89. They were chosen by the builder's pre-set rule from the calibration of 15 October 2026, 14:17 EDT, which listed readout errors of 0.26% to 0.32% and T1 of 137 to 366 µs. `measure_2` took 1.38 µs, so consecutive readouts were 1.44, 5.44 and 41.4 µs apart in A0, A1 and A2 (the design assumed 1.76 µs readouts and 1.82 µs gaps). Each main condition received 400 shots per parameter set: A0 438 sets, A1 251, A2 164, B0 1314, C2 32.

There are two deviations from the design. First, one job holding PUBs of very different sizes fails with IBM error 1520, so the main run became a batch of five jobs. As a result, conditions ran back to back rather than interleaved shot by shot. Second, B0 was split into two PUBs and rejoined when saved. Neither changes the planned statistics.

## 2. Calibration checks

1. **Pulse amplitude.** The fitted `sx` amplitude errors are -0.13% to +0.47%. The amplitude term subtracted from `d_lag1` is at most 5.9e-5, against standard errors of 3e-4 per qubit in A0.
2. **Phase generation.** C2 shows no harmonic above order 2 (largest `sqrt(chi^2)` 1.89, threshold 5).
3. **Readout repeatability.** For probe steps that repeat the previous state, the mean product of the two readouts is 0.977 to 0.982 on four qubits, 0.947 on qubit 149 and 0.936 on qubit 154. Calibration readout errors do not predict this spread.

## 3. Primary statistics

Table 1 gives pooled values with standard errors and five-sigma upper limits (value + 5 SE). `Q_fix` bounds `w1 w2 = s_m^2 exp(-2 gap/tau)` for the qubit-anchored completion; `D_fix` is the neighbor covariance minus the amplitude term.

| Condition | Gap | `Q_fix` | Upper limit | `D_fix` | Upper limit |
|---|---|---|---|---|---|
| A0 | 1.44 µs | -0.00009 ± 0.00012 | 5.3e-4 | 0.0044 ± 0.0001 | 5.1e-3 |
| A1 | 5.44 µs | -0.00002 ± 0.00016 | 8.0e-4 | 0.0042 ± 0.0002 | 5.0e-3 |
| A2 | 41.4 µs | 0.00032 ± 0.00043 | 2.4e-3 | 0.0029 ± 0.0004 | 4.9e-3 |

The B0 shape fits, pooled, give the following values with five-sigma upper limits in parentheses:

| Background | `w_D` | `w_Q` |
|---|---|---|
| Harmonics up to order 2 | -0.0024 ± 0.0009 (2.1e-3) | -0.0004 ± 0.0005 (1.9e-3) |
| Harmonics up to order 4 | -0.0049 ± 0.0020 (5.0e-3) | 0.0043 ± 0.0038 (2.3e-2) |

**Correction, 21 December 2026.** The table gives each qubit its own harmonic background. The analysis script committed before the run fitted one background per pair type to all six qubits, although their readout contrasts differ (cosine coefficients of 0.93 to 0.98), and the mismatch leaked into the pooled `w_D`. On noiseless data with `w_D` = 0 at the run's own angles, that fit returns -0.0008 at order 2 and +0.0006 at order 4; separate backgrounds return zero. The design note says only "pooled over qubits", so this is a change of analysis made after the data. The superseded values were `w_D` = -0.0032 ± 0.0009 (order 2) and -0.0043 ± 0.0020 (order 4, limit 5.6e-3), and `w_Q` = -0.0002 ± 0.0005 and 0.0043 ± 0.0038. The per-qubit fits do not change, and their pooled mean agrees with the corrected values. The pilot's P0 fit was corrected the same way and stays within one standard error of zero.

Several features are noteworthy:

1. **Qubit-anchored completion: null.** Both `Q_fix` and `w_Q` are consistent with zero at every gap and on every qubit; no `Q_fix` value per qubit exceeds 2 standard errors. The limits are `w1 w2 < 5.3e-4` at a 1.44 µs gap and `< 2.4e-3` at 41.4 µs. Equivalently, `s_m < 0.023` per readout when `tau` is much longer than the gap.
2. **Detector-anchored completion: no cusp.** The fixed-angle statistic `D_fix` exceeds five standard errors at all three gaps, which decision rule 3 assigns to conventional memory unless the shape fit shows a cusp. It shows none. A detector-anchored persistence gives `w_D >= 0`; the order-4 fit bounds it at `w_D < 5.0e-3` for a 1.44 µs gap (corrected 21 December 2026 from 5.6e-3).
3. **The run does not settle whether order 2 suffices.** The pooled `w_D` is negative by 2.7 standard errors at order 2 and by 2.5 at order 4. A negative value is a sign no completion can produce, and neither reaches three standard errors, so the scan does not establish harmonics above order 2. They are allowed when the readout is not diagonal in the energy levels (Proposition 2's bound of 4 for a qubit with one leakage level), so the order-4 limit remains the one to quote. (Corrected 21 December 2026: the earlier text read a 3.5 standard-error value from the shared-background fit as evidence that order 2 is incomplete.)
4. **No shared-amplifier signal.** Covariances between qubits read in parallel are consistent with zero (largest |z| 2.0 over 15 pairs, two lags and three conditions). The exploratory covariance between consecutive executions is also consistent with zero.

## 4. Where the `D_fix` excess comes from (exploratory, not pre-registered)

1. **The excess spans the whole shot.** On most qubits the covariance at lags 2 to 8 is about as large as at lag 1. For qubit 149 in A0, for example, it is 0.0078 at lag 1 and 0.0076 to 0.0085 at lags 2 to 8. Renewal persistence gives `d_lag2 = d_lag1^2`, about 2e-5 here, so it cannot produce this. Centering by the mean at each shot index leaves the excess unchanged, so it varies from shot to shot rather than drifting across the job.
2. **At the 41.4 µs gap the lag spectrum decays.** It falls over two to three records, a lifetime of order 100 µs.
3. **Long runs of "1" are asymmetric.** In A0, shots containing at least 10 consecutive "1" readings exceed a within-shot shuffled reference on every qubit: 3.0% to 4.1% of shots against 2.8% to 3.6%. Shots with 10 consecutive "0" readings match their reference within 0.3 percentage points (exploratory; `analysis/cloud_run_diagnostics.py`, output `diagnostics_exploratory.json` in the run directory). A detector-anchored hidden variable would produce runs of both values equally. The asymmetry instead fits episodes in which the qubit reads "1" persistently for about 100 µs, such as leakage out of the qubit levels.
4. **Two qubits deviate at lag 1.** Qubit 11 shows a negative lag-1 covariance (-0.0044 in A0, -0.0020 at 41.4 µs) on top of a positive background. Qubit 109 shows a lag-1 excess of about 0.007 over its background. Neither is explained here. (Explained in Section 14, 25 December 2026: an error of the two-pulse step.)

## 5. Status

The main run is complete as designed. The leak-tagged follow-up of Section 7 then used 178 s, leaving 20 s of the 600 s open-plan allowance. IBM counts the allowance over a rolling 28-day window (the API reports the window as the 28 days before each query), so the 15 October charges leave it on 12 November 2026.

## 6. Leakage analysis (exploratory, after the run)

This section was added on 15 October 2026 after the results above. Its tests and model were chosen after seeing the data. The model code is `analysis/cloud_run_leakage.py`, with output `data/cloudrun/2026-10-15_main/leakage_exploratory.json`. The flip-step counts come from B0 probe steps with `|phi| < 0.15`, computed by `analysis/cloud_run_diagnostics.py` (output `diagnostics_exploratory.json`). Several features are noteworthy:

1. **Flip steps fail in the wrong direction.** A flip step should turn the previous outcome x into -x. On every qubit, failures that read "1, 1" outnumber failures that read "0, 0", by factors of 1.2 to 3.6 (for example 2.53% against 1.05% on qubit 149). Readout errors dominated by decay of |1> would favor "0, 0".
2. **The failures persist.** After the previous five readouts all read "1", a "1, 1" flip failure occurs in 5% to 24% of cases, against 1.6% to 5.6% after a single "1". A state that reads "1" and ignores the pulses persists over several readouts. Qubits 154 and 149 have the highest rates after a single "1" (5.6% and 5.2%), and also the largest shot-wide covariance and the worst repeatability.
3. **A three-level model fits the 1.44 µs gap.** The model adds a leaked level to quantum mechanics, with no hidden variable: the level reads "1", is entered during readouts and decays back to |1>. Fitted by maximum likelihood to the first 400 parameter sets and 200 shots of B0 (5.1e6 records per qubit, about 15% of the chain), it gives leak-in probabilities of 5.3e-5 to 1.8e-3 per readout and leaked lifetimes of 53 to 107 µs. On qubit 154 the leaked level reads "1" only 74% of the time. On one synthetic chain of the same size, the fit returns five of the six parameters within 5% and the smaller leak-in probability within 26% (`analysis/cloud_run_leakage_recovery.json`). At the 1.44 µs gap it reproduces the A0 covariance at lags 2 to 8 on every qubit, with mean differences between -0.0004 and 0.0008.
4. **The model is incomplete at longer gaps.** It under-predicts the lag-2 to lag-8 covariance by 0.0006 to 0.0027 at 5.44 µs and by 0.0003 to 0.0016 at 41.4 µs, on every qubit. The leakage therefore depends less on the number of readouts than a model of leakage caused only by readouts allows.
5. **Two qubits show lag-1 effects of opposite sign.** Beyond the model, qubit 11 shows a lag-1 covariance of -0.0080 ± 0.0004 at 1.44 µs (-0.0019 ± 0.0011 at 41.4 µs), and qubit 109 shows +0.0070 ± 0.0004 (+0.0062 ± 0.0011). Neither shows a cusp in the shape fit, so both are conventional. (Corrected 25 December 2026: the earlier text called them readout memory. The same angle scan shows a second harmonic of their size, which makes them an error of the pulse step; Section 14.) Pooled over qubits, the lag-1 residual at 1.44 µs is -0.0002 ± 0.0001, near zero largely because these two offset each other; at 5.44 and 41.4 µs it is +0.0018 ± 0.0002 and +0.0027 ± 0.0004. It is therefore not a valid limit on persistence.

A follow-up that tags leakage directly is designed in `notes/CLOUD_RUN_FOLLOWUP_DESIGN.md`.

## 7. Follow-up: leak-tagged chains (pre-registered)

The design (`notes/CLOUD_RUN_FOLLOWUP_DESIGN.md`) and its analysis were committed before the data (commit 992b41a). Four jobs ran on ibm_kingston on 15 October 2026, using the same six qubits:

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

   Values in parentheses are five-sigma upper limits for qubits within five standard errors of zero, except qubit 149 at 1.44 µs, where the parenthesis gives the significance. At 41.4 µs, 11% to 19% of checks follow neither the normal nor the leaked pattern (1.1% to 4.3% at 1.44 µs), so leaked blocks that lose a "1" to T1 decay can pass as clean; qubit 109's rise to +0.0125 (3.1 combined standard errors above 1.44 µs) carries that caveat. As expected, qubits 11 and 109 carry covariances of opposite signs. (Corrected 25 December 2026: the earlier text called these readout memory; they are errors of the pulse step, and qubit 109's rise at 41.4 µs is not established. Section 14.) Qubit 154 also turns negative once its leakage is removed, and qubit 149 is negative at 3.9 standard errors.
3. **S3: no structure within blocks.** Clean lag-2 and lag-3 covariances are within 0.0015 of zero at 1.44 µs on every qubit.
4. **S4: leakage enters during idle time as well as during readouts.** When the readout rate falls by a factor of 3.8 from T0 to T1, the leaked-check fraction changes by factors of 0.59 to 1.28. It is 0.13% to 1.22% of checks. By the pre-registered rule this reads as leakage that follows elapsed time. The rule assumed a steady leaked population, however, and each shot starts unleaked: a T0 shot lasts about 95 µs, comparable to the leak lifetimes. A one-level model with that buildup (exploratory, `analysis/cloud_run_diagnostics.py`) predicts factors of 0.35 to 0.59 if leakage enters only during readouts and 1.3 to 2.2 if it enters only with elapsed time, for lifetimes of 20 to 120 µs. At each qubit's measured lifetime the observed factor lies between, so both contribute. Persistence after two leaked checks gives leak lifetimes of 9 to 75 µs at T0 and 23 to 124 µs at T1. These are lower limits, because false flags and imperfect detection of the leaked level shorten the apparent persistence. At 41.4 µs, T1 decay during the 40 µs delays raises the fraction of checks in neither pattern from 1.1% to 4.3% (at T0) to 11% to 19%, so T2's leak flags are not interpretable. The design did not anticipate this. (25 December 2026: false flags also inflate the 5.44 µs fractions; Section 14.3 gives onsets corrected for them.)

What follows for the completions:

1. **Detector-anchored completion.** On qubits 21 and 89, the clean neighbor covariance at 1.44 µs is consistent with zero, and five-sigma limits of `w_D < 2.8e-3` and `< 2.1e-3` follow for those readouts. At 5.44 µs, qubits 21, 154, 149 and 89 give limits of 1.6e-3 to 4.2e-3. These fixed-angle limits assume that conventional lag-1 contributions on a qubit are not negative. Qubits 11, 154 and 149 show that negative contributions occur on this device, so the shape-fit limit of Section 3 (`w_D < 5.0e-3`, pooled; corrected 21 December 2026 from 5.6e-3) remains the one that needs no such assumption.
2. **Qubit-anchored completion.** The follow-up was not designed to test it, and the main-run limits stand.
3. **Against the design's expectations.** S1 vanished at 1.44 µs (judged about 60% likely) and at 5.44 µs (about 40%). S2 was nonzero on qubits 11 and 109 (about 85%). Leakage met the rule's criterion for following elapsed time, against an even chance of following readouts; allowing for the buildup within a shot, readouts and idle time both contribute (item 4).


## 8. Add-on: one leak-tagged condition on ibm_fez (pre-registered)

The design is Section 9 of `notes/CLOUD_RUN_FOLLOWUP_DESIGN.md`, committed before the data (commit d501525). Job db8pactckpjs73b1f6m0 ran on ibm_fez on 15 October 2026 and was charged 15 s.

- **Qubits:** 124, 26, 86, 144, 2 and 6, chosen by the builder's rule from the 22:46 EDT calibration.
- **Condition:** F0, the T0 chain with a 1.39 µs record period, 88 sets x 400 shots, plus the amplitude check.
- **Amplitude terms:** at most 7.6e-5.

Several features are noteworthy:

1. **S1: tagging removes the shot-wide background here too.** Without selection, the cross-block covariance is 0.0016 to 0.0031 on qubits 124, 26, 144 and 6, and near zero on 86 and 2. After removing leak-tagged blocks, the pooled value is -0.0003 ± 0.0004.
2. **S4: leakage is milder than on ibm_kingston.** Leaked checks are 0.12% to 0.65% of checks, against 0.15% to 1.22% on kingston at the same spacing. Lifetimes from persistence are 15 to 41 µs, against 9 to 75 µs on kingston (lower limits in both cases).
3. **S2: the clean neighbor covariance is positive on three qubits.**

   | Physical qubit | Clean neighbor covariance | Five-sigma upper limit |
   |---|---|---|
   | 124 | +0.0036 ± 0.0009 | 8.4e-3 |
   | 26 | +0.0001 ± 0.0010 | 4.9e-3 |
   | 86 | -0.0008 ± 0.0009 | 4.0e-3 |
   | 144 | +0.0038 ± 0.0010 | 8.6e-3 |
   | 2 | -0.0017 ± 0.0009 | 3.0e-3 |
   | 6 | +0.0051 ± 0.0009 (flagged) | |

   The pooled value is +0.0017 ± 0.0004. Only qubit 6 is beyond five standard errors; qubits 124 and 144 are at 3.8 and 4.0. At a fixed angle these positive values can be conventional or detector-anchored persistence. On ibm_kingston a positive value appeared on one qubit (109), alongside negative values on three others. (Corrected 25 December 2026: the earlier text called the conventional part readout memory and said that only a shape scan would separate the two. The November chains separate them without one; Section 14.)
4. **Allowance.** The rolling 28-day window then stood at 595 s consumed and 5 s remaining; these charges leave it on 12 November 2026.

## 9. Paid ibm_fez repeat (pre-registered)

### 9.1 First attempt: cancelled, no data

The repeat of Section 10 of the follow-up design ran as job db8plalckpjs73b1fung on the author's pay-as-you-go instance. IBM cancelled it at the end of execution after charging 58 s (about $93, charge status still "pending" on 16 October), and no results can be retrieved. The likely cause is the instance's 63 s usage limit: IBM cancels running jobs when a pay-as-you-go instance reaches its cost limit. The records of the attempt are in `data/cloudrun/2026-10-15_fezrepeat/`.

### 9.2 Rerun

The author raised the instance's cost limit to $250. The same job then ran as db8pnu8b3g5c73egp3l0 on ibm_fez, on the F0 qubits, and was charged 58 s (about $93). The records are in `data/cloudrun/2026-10-15_fezrepeat_rerun/`.

| Physical qubit | F0, 1.39 µs | G0, 1.39 µs | G1, 5.39 µs |
|---|---|---|---|
| 124 | +0.0036 ± 0.0009 | +0.0041 ± 0.0006 (flagged) | +0.0056 ± 0.0009 (flagged) |
| 26 | +0.0001 ± 0.0010 | -0.0007 ± 0.0006 | +0.0015 ± 0.0009 |
| 86 | -0.0008 ± 0.0009 | -0.0009 ± 0.0006 | +0.0005 ± 0.0009 |
| 144 | +0.0038 ± 0.0010 | +0.0054 ± 0.0006 (flagged) | +0.0042 ± 0.0009 |
| 2 | -0.0017 ± 0.0009 | -0.0029 ± 0.0006 | -0.0023 ± 0.0008 |
| 6 | +0.0051 ± 0.0009 (flagged) | +0.0051 ± 0.0006 (flagged) | +0.0057 ± 0.0009 (flagged) |

All values are clean neighbor covariances. The pre-registered readings give the following:

1. **Reproducible.** On every qubit, G0 agrees with F0 within 1.43 combined standard errors. The positive covariance on qubits 124, 144 and 6 is confirmed at 6.4, 8.5 and 8.2 standard errors. Qubit 2 is reproducibly negative, at -4.6 standard errors in G0, so its covariance is conventional.
2. **Level with spacing.** From G0 to G1 the six qubits change by +1.39, +2.03, +1.31, -1.18, +0.58 and +0.56 combined standard errors (qubits 124, 26, 86, 144, 2 and 6), and none rises by the threshold of three fixed in advance. The rule fixed in advance therefore excludes the detector-anchored completion on none of them. A level value fits both a conventional cause and a persistence time much longer than 5 µs. (Corrected 25 December 2026: a pulse-step error is level by construction, because the added delay precedes both pulses. The November chains exclude persistence as the whole carrier on these qubits; Section 14.)
3. **S1 and S4 hold.** The clean cross-block covariance is consistent with zero at both spacings (-0.0003 ± 0.0002 and +0.0003 ± 0.0003). Leaked checks are 0.18% to 0.74% at both spacings. The G1-to-G0 ratio of 0.99 to 1.87 per qubit is closer to the buildup model's prediction for leakage that enters with elapsed time (1.3 to 2.3) than for leakage only during readouts (0.34 to 0.59). (25 December 2026: these are raw flag ratios. On qubit 124 the ratio of 1.87 falls to 0.70 once false flags are removed; Section 14.3.)


## 10. Eigenstate repeat/flip on ibm_fez, 19 November 2026 (pre-registered)

The design is candidate G (E0) of `notes/CLOUD_RUN_NEXT_DESIGN.md`, Section 2G, committed before the data in ed166a4 (2 November 2026). Commit 693e4f4 changed the submit script's failure handling, the missing-T1 flag and the wording of the no-flag summary after an outside pre-submission review, also before the data; no statistic or threshold changed. The records and report are in `data/cloudrun/2026-11-19_eig/`, and every number below comes from its `report.json` or `job.json`.

### 10.1 What ran

The run was submitted at 12:33 EST on 19 November 2026 as one batch of nine jobs, all done, with results after 426 s. IBM charged 415 s against the 411.5 s estimate:

| Job | IBM job IDs | Contents | QPU time charged |
|---|---|---|---|
| Checks | dbvj5tg13mdc73dfeok0 | C2 phase check (40 sets), amplitude check | 7 s |
| AS | dbvj5tol0c4s739lqkj0 | assignment calibration, 199 sets | 23 s |
| E0, seven parts | dbvj5u813mdc73dfeol0, dbvj5ugl0c4s739lqkkg, dbvj5uo13mdc73dfeon0, dbvj5v9cn7vc73eh12gg, dbvj5vgl0c4s739lqkm0, dbvj5vol0c4s739lqkn0, dbvj609cn7vc73eh12i0 | 2572 sets of the 72-record chain, rejoined when saved | 7 x 55 = 385 s |

Every condition ran 400 shots per set. Eight qubits ran in parallel, 576 mid-circuit readouts per shot, which the October runs (at most 384) had not tried; IBM accepted it. The controls 124, 144 and 6 are the October fez positives. The builder's rule picked the five fresh qubits 50, 23, 59, 114 and 132 from the calibration at submission, with the other October fez qubits 26, 86 and 2 excluded. That calibration listed readout errors of 0.27% to 0.40% and T1 of 94 to 211 µs. `measure_2` took 1.34 µs and the record period was 1.39 µs, the period of the October F0 and G0 conditions.

### 10.2 Pre-registered reading

**Withdrawn 20 November 2026 (Section 13).** The null of this reading takes its errors from AS, which drifts by up to 0.93 points within hours; the reanalysis finds no eigenstate memory above 3e-4 on any qubit.

The primary statistic is the contrast `flip_agree_1 - repeat_agree_1` on each qubit, read against that qubit's own simulated conventional null. The null is built from the qubit's AS assignment errors, its run-day T1 and its leaked-check fraction. A reading needs a deviation beyond 3 combined standard errors on both the clean and clean_next masks, with one sign. A negative deviation is positive memory (a reported "1" makes the next readout of |0> report "1"), and a positive deviation is negative memory (a reported "1" makes the next readout of |1> report "0").

| Physical qubit | Role | Contrast, clean | Null | Deviation, clean | z, clean / clean_next | Reading |
|---|---|---|---|---|---|---|
| 124 | control | +0.0056 | +0.0046 | +0.0010 ± 0.0006 | +1.69 / +1.86 | consistent with the null |
| 144 | control | +0.0033 | +0.0003 | +0.0031 ± 0.0009 | +3.56 / +3.99 | negative memory |
| 6 | control | -0.0029 | -0.0003 | -0.0026 ± 0.0005 | -5.63 / -4.61 | positive memory |
| 50 | fresh | -0.0002 | +0.0007 | -0.0009 ± 0.0005 | -1.79 / -1.51 | consistent with the null |
| 23 | fresh | -0.0082 | -0.0089 | +0.0007 ± 0.0009 | +0.77 / +1.69 | consistent with the null |
| 59 | fresh | +0.0012 | +0.0060 | -0.0048 ± 0.0007 | -6.67 / -5.70 | positive memory |
| 114 | fresh | +0.0071 | +0.0022 | +0.0049 ± 0.0008 | +5.83 / +6.45 | negative memory |
| 132 | fresh | -0.0013 | -0.0034 | +0.0021 ± 0.0008 | +2.79 / +3.18 | consistent with the null |

Several features are noteworthy:

1. Four of the eight qubits read memory on eigenstate readouts, two of each sign: 144 and 114 negative, 6 and 59 positive. Two of the three controls and two of the five fresh qubits read memory, so on this device the effect is not confined to the qubits the October runs selected. This answers the device-specificity question E0 was designed for.
2. Qubit 132 misses the threshold on the clean mask (+2.79) and passes it on clean_next (+3.18). The rule needs both, so it reads consistent.
3. The deviation's standard error (5e-4 to 9e-4) is mostly the null's. The contrast itself has a statistical error of about 1e-4 per qubit. The null's error is dominated by the AS calibration propagated through the saved sensitivities, as the design anticipated.
4. The null contrast ranges from -0.0089 (qubit 23) to +0.0060 (qubit 59) across qubits. That spread comes mainly from the static readout asymmetry (`e1 - e0` of -0.03% to +0.94% from AS). It is larger than every deviation in the table, which is why the design builds the null per qubit.

### 10.3 Equator comparison and secondary statistics

The clean B lag-1 covariance on the equator steps of the same chain is the October statistic at the same 1.39 µs period. All values are ± 0.0002:

| Physical qubit | 124 | 144 | 6 | 50 | 23 | 59 | 114 | 132 |
|---|---|---|---|---|---|---|---|---|
| Clean B lag-1 | +0.0035 | +0.0052 | +0.0051 | -0.0013 | 0.0000 | +0.0060 | -0.0001 | -0.0004 |

Several features are noteworthy:

1. On the controls the equator values repeat the October G0 values five weeks later (+0.0041, +0.0054 and +0.0051 ± 0.0006 in Section 9.2).
2. The equator and eigenstate readings do not line up qubit by qubit:
   - Qubit 124 has a positive equator covariance and an eigenstate contrast at its null. That is the design's B-only case (pulse-through memory with a different eigenstate mapping, or persistence), and a fixed angle cannot separate those two.
   - Qubit 144 is positive on the equator and reads negative memory on eigenstates.
   - Qubit 114 has no equator covariance and the largest negative eigenstate reading.
   - Qubits 6 and 59 are positive in both.

   The equator covariance does not separate memory from persistence, so this is no contradiction, but the October equator values would not have predicted the eigenstate readings. (25 December 2026: the eigenstate readings are withdrawn, Section 13, and the equator covariance is a pulse-step error, Section 14.)
3. The repeat fidelities on the clean mask are 0.9846 to 0.9933 and the flip fidelities 0.9797 to 0.9910. On the secondary fidelity rule, repeat fidelity falls below the null on qubits 144 and 50, and flip fidelity on qubit 50.
4. The in-run assignment errors from AS are e0 = 0.12% to 0.67% and e1 = 0.34% to 1.16%. Leaked checks are 0.17% to 1.56% (qubit 23 highest), and 92.5% to 95.9% of blocks are clean.
5. The checks are clean. The amplitude terms are at most 3.3e-5, and the phase check's largest harmonic above order 2 is 2.42 (flag at 5).

### 10.4 Flags and limits

The report raises two kinds of flags beyond the readings:

1. On all eight qubits, the clean-mask flip fidelity is 0.0003 to 0.0018 below the clean_next value. This means leaks starting inside R or P are material on this device. The reading already requires both masks, and the four readings hold on both.
2. On qubits 23 and 59, the unselected P flip fidelity differs from the F1 control flip by -0.0007 and -0.0004. On qubit 59 that difference is less than a tenth of the contrast deviation.

Three limits bound what the readings mean. These are judgement calls stated after seeing the data, not pre-registered tests:

1. The null is a model built here. Its leak-return and leaked-level readout values (`NULL_LEAK`) were set by hand in the design, and its T1 is the calibration value, not one measured in the run.
2. AS measures each qubit's assignment errors on the first readout of a shot, while E0's readouts come up to 72 records into a chain, and the contrast is as sensitive to readout asymmetry as to memory (design Section 2G, item 4.3). Section 10.5 tests this after the data and finds the first-readout calibration was the null's main error.
3. A reading is memory on eigenstate readouts relative to that conventional model, on this processor and readout at a 1.39 µs period. It is device-level readout behavior relevant to repeated syndrome measurement. It is not a test of superdeterminism or of any completion of the Donadi-Hossenfelder rule beyond what Sections 8 and 9 state.

### 10.5 First-readout calibration versus in-chain readouts (exploratory)

**Withdrawn 20 November 2026 (Section 13).** The in-chain null omits decay during the readout and reads such decay as negative memory and a low in-chain e1; on memoryless synthetic chains it reads "negative memory" at z of 5.6 to 9.9. Neither the offset nor the memory below holds.

This analysis was chosen after seeing the data. The script is `analysis/cloud_run_eig_drift.py`, and every number below is from its output, `data/cloudrun/2026-11-19_eig/drift_exploratory.json`. In the chain model, memory acts only after a reported "1" and T1 acts only on a held |1>. Two fidelities are then free of both:

- `repeat_agree_0`: F2 read "0" and R repeats |0>;
- `flip_agree_0`: R read "0" and P flips to a fresh |1>.

These two give each qubit's in-chain static errors. The contrast deviation is then recomputed against a null with those in-chain errors, where T1 cancels to first order. Derivatives come from per-qubit simulations with common random numbers, and data errors from a bootstrap over parameter sets. A recovery check on a synthetic chain passes before the data are read. It has shifted static errors, +0.4% positive memory, and a T1 of 70 µs against the null's 120 µs, and the analysis recovers the shifts and the memory's contrast effect (-0.0044 ± 0.0003 against -0.0040).

| Physical qubit | In-chain e0 minus AS | In-chain e1 minus AS | Contrast deviation, in-chain null | z, clean / clean_next | Reading against the in-chain null |
|---|---|---|---|---|---|
| 124 | -0.08% | -0.39% | +0.0032 ± 0.0002 | +14.23 / +14.07 | negative memory |
| 144 | -0.12% | -0.12% | +0.0023 ± 0.0003 | +8.83 / +9.08 | negative memory |
| 6 | -0.07% | -0.21% | -0.0020 ± 0.0002 | -12.19 / -6.41 | positive memory |
| 50 | -0.02% | -0.20% | +0.0008 ± 0.0002 | +4.57 / +6.76 | negative memory |
| 23 | +0.07% | -0.20% | +0.0041 ± 0.0003 | +15.14 / +16.62 | negative memory |
| 59 | +0.05% | -0.43% | +0.0007 ± 0.0002 | +3.12 / +5.85 | negative memory |
| 114 | -0.19% | -0.10% | +0.0022 ± 0.0003 | +8.68 / +9.99 | negative memory |
| 132 | -0.17% | -0.33% | +0.0021 ± 0.0002 | +9.02 / +9.28 | negative memory |

The standard errors of the in-chain shifts are 0.004% to 0.009%. Several features are noteworthy:

1. The first readout of a shot differs from the readouts inside the chain. On every qubit, a fresh |1> inside the chain is misread 0.10 to 0.43 points less often than AS found on the first readout. The in-chain e0 is within 0.19 points of AS. Per block, neither shift trends along the chain (all trend |z| at most 2.9, on qubit 59's e0), and block 0 begins at record 0. So the difference sets in by the first R and P readouts (records 6 and 7) and then stays level.
2. That first-readout e1 was the pre-registered null's main error. With the null rebuilt from in-chain errors, the calibration term leaves the uncertainty, and the deviations' errors drop from 5e-4 to 9e-4 to about 2e-4 to 3e-4.
3. Against the in-chain null, 7 of 8 qubits read negative memory and qubit 6 reads positive memory. Qubit 59 reverses sign relative to its pre-registered reading, and qubits 124, 50, 23 and 132 change from consistent to negative memory.
4. Stated without the memory model, the finding is this: on 7 of 8 qubits a |1> read again after a "1" fails more often than a freshly flipped |1> read after a "0", by more than the T1 relaxation that also hits the flip from |1>. That is an outcome-dependent readout error at the 0.1 to 0.4 point level, the error a syndrome qubit sees when its state repeats between rounds.
5. The attribution rests on the chain model. A memory that also acts after a reported "0", for instance one that improves the next readout of |1>, would raise `flip_agree_0` as a lower in-chain e1 does, and this run cannot tell them apart. Both are history-dependent readout errors absent from a first-readout calibration.

The pre-registered reading of Section 10.2 stands as the pre-registered result. This section shows it was dominated by a miscalibrated null. A repeat with the in-chain reading fixed in advance (E0R) is pre-registered in `notes/CLOUD_RUN_NEXT_DESIGN.md` Section 2H.

### 10.6 Allowance

After the run, the rolling 28-day window stood at 415 s consumed and 185 s remaining. These charges leave the window on 17 December 2026.

## 11. Pre-registered repeat of E0 (E0R), 19 November 2026

The design is Section 2H of `notes/CLOUD_RUN_NEXT_DESIGN.md`, committed before the data in 2dbca4f (18:31 UTC). It fixes the in-chain reading of Section 10.5 as the primary reading, with replication, first-readout and drift rules. The records are in `data/cloudrun/2026-11-19_eigrepeat/`. The numbers below come from three saved outputs there:

- `report.json`, the first-readout reading;
- `inchain_reading.json`, the primary reading from `analysis/cloud_run_eig_drift.py`;
- `replication.json`, the Section 2H rules applied by `analysis/cloud_run_eig_replication.py`.

### 11.1 What ran

The run was submitted at 13:37 EST, with the first job created at 18:37 UTC, as four jobs, all done, with results after 148 s:

| Job | IBM job ID | Contents | QPU time charged |
|---|---|---|---|
| Checks | dbvk3r9cn7vc73eh2m6g | C2 phase check, amplitude check | 7 s |
| AS | dbvk3rhcn7vc73eh2m7g | assignment calibration, 199 sets | 23 s |
| E0, two parts | dbvk3rsii22c73cki5s0, dbvk3s813mdc73dfgcpg | 700 sets of the 72-record chain | 2 x 53 = 106 s |

The run used the same eight qubits as E0, pinned by layout, with 400 shots per set. The calibration listed the same T1 values as for E0 (94 to 211 µs) and readout errors of 0.27% to 1.10%. E0R was charged 136 s against the 134.5 s estimate, which leaves 49 s in the window until the 19 November charges expire on 17 December 2026.

### 11.2 Pre-registered reading: the in-chain null

**Withdrawn 20 November 2026 (Section 13).** This reading uses the estimator of Section 10.5, so its replication shows that the statistic repeats, not that its reading holds.

| Physical qubit | In-chain e1 minus AS | Contrast deviation, in-chain null | z, clean / clean_next | E0R reading | Rule 3 against E0 | Drift z, E0R minus E0 |
|---|---|---|---|---|---|---|
| 124 | -0.40% | +0.0029 ± 0.0003 | +10.16 / +9.97 | negative memory | replicated | -0.83 |
| 144 | -0.12% | +0.0014 ± 0.0003 | +4.80 / +4.99 | negative memory | replicated | -2.34 |
| 6 | -0.23% | -0.0013 ± 0.0002 | -6.24 / -4.65 | positive memory | replicated | +2.61 |
| 50 | -0.21% | +0.0002 ± 0.0002 | +1.04 / +3.27 | consistent | inconclusive | -2.17 |
| 23 | -0.20% | +0.0040 ± 0.0003 | +12.34 / +13.35 | negative memory | replicated | -0.19 |
| 59 | -0.24% | +0.0016 ± 0.0003 | +5.67 / +7.24 | negative memory | replicated | +2.48 |
| 114 | -0.64% | +0.0030 ± 0.0003 | +9.11 / +9.42 | negative memory | replicated | +2.14 |
| 132 | -0.30% | +0.0016 ± 0.0003 | +5.92 / +6.57 | negative memory | replicated | -1.48 |

The pre-registered rules give the following:

1. Rule 3 (the reading): seven of eight qubits replicate E0's in-chain reading with the same sign. Qubits 124, 144, 23, 59, 114 and 132 read negative memory, and qubit 6 reads positive memory. Qubit 50 is inconclusive, as Section 2H anticipated: it reads consistent, and its 3-sigma interval includes the E0 value.
2. Rule 4 (the first-readout effect): it replicates on all eight qubits. Inside the chain a fresh |1> is misread 0.12 to 0.64 points less often than AS finds on the first readout of a shot, with standard errors of 0.005% to 0.011%.
3. Rule 6 (drift between runs): no qubit's in-chain deviation changed by more than 3 combined standard errors. The largest change is 2.61 on qubit 6, where the positive memory fell from -0.0020 to -0.0013.

### 11.3 Secondary readings and checks

1. Against the first-readout null (`report.json`), E0R reads positive memory on qubits 6 and 50 and is consistent elsewhere. E0 read four qubits there, and qubit 6 is the only qubit that reads memory in both runs. The first-readout reading is the one Section 10.5 showed to be miscalibrated, and its disagreement between runs fits that.
2. The equator B lag-1 covariance repeats E0 on the controls: +0.0038, +0.0055 and +0.0055 on qubits 124, 144 and 6. It is +0.0058 on qubit 59 and within 0.0012 of zero on the other fresh qubits.
3. Two flags fire: the clean-mask flip fidelity falls 0.0019 and 0.0013 below clean_next on qubits 23 and 59, the two with the most leakage (1.83% and 1.22% of checks leaked).
4. Per block, the in-chain e0 trends along the chain on qubits 124 and 59 (trend z of +3.6 and +3.1). Neither e1 nor the contrast deviation trends on any qubit (all |z| at most 2.4). This is not a pre-registered statistic.
5. The amplitude terms are at most 6.6e-5. The phase check's largest harmonic above order 2 is 3.53 (flag at 5).

### 11.4 What E0 and E0R establish together

**Withdrawn 20 November 2026 (Section 13).** Items 1 and 2 are withdrawn; Section 13 gives what the two runs establish.

1. On these eight ibm_fez qubits, the first mid-circuit readout of a shot misreads |1> more often than readouts inside a chain, by 0.1 to 0.6 points. This was found after E0's data and confirmed in a run fixed in advance. Any per-qubit error model built from first-readout assignment data carries this offset into the rounds after the first.
2. Against in-chain errors, eigenstate readouts carry a history-dependent error of 0.1 to 0.4 points on seven of eight qubits (Section 10.5, item 4, gives the model-light statement). It has a stable sign per qubit and is negative on six of them. The attribution to memory after a reported "1" rests on the chain model: memory that also acts after a "0" cannot be separated from an in-chain static shift with these chains.
3. The pre-registered first-readout reading of Section 10.2 stands as recorded. It is superseded as a measurement of memory by the in-chain reading, which is pre-registered for E0R.

## 12. Heralded assignment calibration (AH), 19 November 2026 (pre-registered)

The design is Section 2I of `notes/CLOUD_RUN_NEXT_DESIGN.md`, committed before the data in 8be925d. Two jobs ran on the same eight ibm_fez qubits: dbvoeqthdvas73bie880 (AH, 138 sets, 17 s) and dbvoeqthdvas73bie890 (AS, 119 sets, 15 s), 400 shots each. The first job was created at 23:34 UTC, about 5 hours after E0R. The total charge was 32 s, and the window now has 17 s left until the 19 November charges expire on 17 December 2026. Numbers come from `report.json` and from `herald_reading.json`, written by `analysis/cloud_run_herald.py --evaluate`.

### 12.1 Pre-registered readings

1. Question 1 reads "heralding removes a first-readout excess in e1". The pooled `d1 = e1_AS - e1_H` is +0.16 ± 0.03 percentage points (6.1 standard errors).
2. Question 2 reads "consistent with an initialization population alone". The pooled `d1 - d0` is +0.08 ± 0.03 points (2.5 standard errors, under the threshold of 3).
3. The secondary per-qubit comparison finds heralded e1 matching E0R's in-chain e1 on 2 of 8 qubits.

### 12.2 Per qubit (descriptive, not a pre-registered per-qubit test)

| Physical qubit | d0 = e0_AS - e0_H | d1 = e1_AS - e1_H | d1 - d0 | Herald reads "1" |
|---|---|---|---|---|
| 124 | +0.06 ± 0.03 | +0.19 ± 0.07 | +0.13 ± 0.08 | 0.15% |
| 144 | -0.11 ± 0.07 | -0.04 ± 0.07 | +0.08 ± 0.10 | 0.70% |
| 6 | +0.08 ± 0.04 | +0.95 ± 0.09 | +0.86 ± 0.09 | 0.21% |
| 50 | +0.12 ± 0.04 | +0.11 ± 0.05 | -0.02 ± 0.06 | 0.29% |
| 23 | +0.06 ± 0.08 | -0.08 ± 0.08 | -0.14 ± 0.11 | 0.70% |
| 59 | +0.32 ± 0.07 | +0.17 ± 0.09 | -0.14 ± 0.11 | 0.66% |
| 114 | +0.01 ± 0.06 | +0.02 ± 0.09 | +0.01 ± 0.11 | 0.37% |
| 132 | +0.09 ± 0.04 | -0.02 ± 0.07 | -0.11 ± 0.08 | 0.21% |

All differences are in percentage points. Several features are noteworthy:

1. Qubit 6 carries most of the pooled excess. Its d1 is +0.95 points (11 standard errors) and its d1 - d0 is +0.86 points (9 standard errors), so on that qubit an initialization population does not explain the first-readout e1 excess. On every other qubit, d1 lies within 2.7 standard errors of zero.
2. On most qubits, heralding lowers e0 by 0.06 to 0.32 points. This is what an excited population left after the shot's initialization would do. On those qubits it is the same size as d1.
3. The first-readout calibration drifted within the day. Between E0R and AH, the AS e1 changed by -0.48, +0.93 and -0.79 points on qubits 144, 6 and 114 (6 to 11 standard errors), and qubit 6's AS e1 rose from 0.43% to 1.36%. Comparisons across sessions are therefore not informative: the secondary 2-of-8 match, and any comparison of AH with the E0 and E0R in-chain values. Within-session differences are the reliable ones.
4. (The in-chain offset compared here is withdrawn; Section 13.) The uniform in-chain e1 offset of E0 and E0R (0.10 to 0.64 points on every qubit, inferred through the chain model) is not reproduced as a uniform first-readout excess here. Heralding a single readout recovers the excess on qubit 6 only. The two measurements differ in session, in calibration state, and in what they compare: a second readout against the in-chain readouts deep in a 72-record chain. This run does not settle which of these explains the difference.

### 12.3 What it means

The pre-registered pooled readings stand: heralding lowers e1, and the pooled pattern does not exclude an initialization population. Per qubit, the effect is heterogeneous and drifts within hours. An initialization population of up to about 0.3 points is visible in e0 on several qubits, and qubit 6 shows a large e1 excess that heralding removes and initialization does not explain. For error models of rounds after the first, the practical conclusion is unchanged and now rests on two methods: calibrate assignment errors after a heralding readout, in the same session. The mechanism of the in-chain offset remains open. (Superseded: Section 13 finds no uniform in-chain offset; within each run, in-chain readouts of a fresh |1> match AS to within 0.23 points, with either sign.)

## 13. Reanalysis of E0 and E0R with a memoryless readout instrument, 20 November 2026

**Corrected 25 December 2026 (Section 14.4).** Items 1 to 3 of Section 13.2 carry corrections in brackets: the limits there are statistical only, the implied T1 used the wrong time base, and part of the state-changing misreads on two qubits are failed flips. The repetition-code numbers of Section 13.4 are replaced.

An outside referee report (20 November 2026) showed that the in-chain estimator of Sections 10.5 and 11 is biased. Its simulator lets a |1> decay only after the readout has reported it, so a decay during the readout (report "0", state |0>) counts as a misread that leaves |1>. A misread that leaves |1> is followed by a failed flip at P, while a decay is followed by a successful one, so the estimator turns decay into a low in-chain e1 and a positive contrast deviation. On memoryless synthetic chains of the E0R size with part of each period's decay early in the readout (T1 100 to 200 µs), it returns in-chain e1 shifts of -0.13 to -0.33 points and "negative memory" at z of 5.6 to 9.9 (`analysis/cloud_run_eig_instrument_legacy.json`, from `analysis/cloud_run_eig_instrument.py legacy`).

The reanalysis was chosen after the E0, E0R and AH data and that report. Its model, synthetic tests and reading rule were committed (66ef280) before it was applied to the records (7a0b555). Outputs: `instrument_reading.json` and `instrument_derived.json` in each run directory, and `instrument_reading_gdn0.005.json` and `_gdn0.05.json` for E0R.

### 13.1 Method

- Data: per block, the 32 outcome patterns of the five eigenstate-linked records (x = record 3, F1, F2, R, P), on two masks that use only the neighboring blocks' checks: prev (previous check normal) and prev_next (previous and next checks normal). The block's own records are not selected.
- Model: a memoryless readout instrument on the populations of |0>, |1> and a leaked level. For input |s> a readout reports wrong and leaves the state (e_s), or reports wrong and moves to the other level (d_s, separately at the flip steps and at R; decay during the readout or a pulse error). Leak-in g_s, leaked readout q2, leak return fixed at 0.015 per step, free joint distribution after x, and on prev_next a free weight for blocks that end leaked.
- Memory: m_s = e_s after a reported "1" minus e_s after a reported "0". m0 > 0 biases toward repeating a "1", m1 > 0 toward switching from it.
- Gauge: a level change just before a readout and one during it give the same patterns, so all transitions between reports go into d_s; m_s, e_s and the total misread of a fresh |1> do not depend on this.
- Errors: each standard error is the larger of two estimates. One comes from the curvature of the likelihood (the Fisher information) and treats every block as independent. The other splits the parameter sets, in run order, into 16 consecutive groups, refits 16 times with one group left out each time, and takes the spread of the refitted values (a jackknife); because each group covers one stretch of the run, it also includes drift during the run. Reading rule: |m_s| beyond 3 standard errors on both masks with one sign.
- Synthetic tests (`analysis/cloud_run_eig_instrument_selftest.json`, 240,000 shots each): no memory read on two memoryless chains with decay during the readout (|m_s| < 1e-4); injected m1 = 3e-3 recovered as (2.94 ± 0.10)e-3 and (2.99 ± 0.12)e-3; m0 = +2e-3 with m1 = -1.5e-3 recovered within 5e-5.

### 13.2 Results (prev_next mask; m in units of 1e-4; Delta e1 = in-chain fresh-|1> misread minus the run's AS e1, in points)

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

Several features are noteworthy:

1. Eigenstate memory stays below 3e-4 on every qubit in both runs (largest m1 = (-2.8 ± 0.9)e-4, qubit 23, E0R), with 3-sigma upper limits below 5.5e-4 [statistical only; with model systematics the limits are 1.4e-3 for |0> and 0.9e-3 for |1>, Section 14.4]. The rule flags m1 of +0.3e-4 to +0.6e-4 on qubits 6, 50 and 132 in E0 and +0.8e-4 on qubit 6 in E0R, all where the state-preserving e1 sits near zero, and qubit 23 in E0 (m1 = -2.0e-4, m0 = +1.7e-4), which E0R does not repeat under the rule. On the looser prev mask m0 reaches +7e-4 on qubit 6 and +4e-4 on qubit 23, from leaks that start inside the block.
2. The equator covariance of the same shots does not reach the eigenstate readouts [because it is an error of the pulse step that vanishes, or mostly vanishes, for flips and repeats; Section 14.1]. A readout that tends to repeat its report gives m0 - m1 = 2D; on the four qubits with equator covariance (124, 144, 6, 59) m0 - m1 is at most 1.1e-4 in magnitude, against 2D of 7.0e-3 to 1.2e-2.
3. On qubits 124, 6, 50 and 132 nearly every misread of |1> changes the state (state-preserving share below 7%); the share is about 30% on qubit 23 and 42% to 70% on qubits 144, 59 and 114. A |1> held through one more period gains 0.84% to 1.91% of state-flipping error, which read as decay implies T1 of 72 to 165 µs, 0.55 to 1.14 times the calibration values. [Corrected: the decay per period is d1r - d0r, 1.2% to 2.5%, which implies T1 of 55 to 118 µs, 0.45 to 0.84 of calibration. On qubits 6 and 50 a large part of the state-changing misreads are failed flips, not decay; Section 14.4.]
4. In-chain readouts of a fresh |1> match the run's AS to within 0.23 points, with either sign; beyond 3 standard errors only on qubit 59 (E0), 23 (E0R) and 132 (both runs, -0.13 and -0.12).
5. Fit quality: the memoryless fits give deviances of 21 to 288 on 17 degrees of freedom on prev_next and fail a goodness-of-fit test on most qubits; with memory freed, 18 to 230 on 15, and the largest pattern-frequency difference is 1.5e-4.
6. Changing the fixed leak return from 0.015 to 0.005 or 0.05 moves m_s on prev_next by at most 5e-5 in E0R and changes no reading.

### 13.3 What is withdrawn and why

1. The pre-registered first-readout reading (Section 10.2; E0R's in 11.3): its null contrast moves by +1.00 per unit change of e1 and -1.92 per unit of e0 (`analysis/cloud_run_eigenstate.json`), so an AS e1 off by 0.2 to 0.5 points moves it by the 2e-3 to 5e-3 of the reported deviations, and AS drifted by up to 0.93 points within hours (Section 12).
2. The in-chain reading and the first-readout offset (Sections 10.5 and 11): biased by decay during the readout, as above. E0R used the same estimator, so its replication shows that the statistic repeats.
3. The secondary AH comparison with E0R's in-chain e1 (Section 12.1, item 3): the in-chain value is from the withdrawn estimator.

What stands: the equator covariance of the same shots and its five-week repeat on the controls; the AH readings and the drift of first-readout calibrations; all October results. (25 December 2026: the October values stand; their reading as memory does not. Section 14.)

### 13.4 Repetition-code estimate, updated

**Replaced 25 December 2026 (Section 14.5).** The decoder graph of this version allowed data errors in the final layer, where the simulation has none. The leakage factor at d = 7 is 7.4, not 8.5.

`analysis/qec_memory_impact.py` now compares each case with a rate-matched control (independent errors at the same average misread rate). Readout memory of 0.2% and 0.4%, 4 to 7 times the upper limits above, gives ratios of 0.88 to 1.19, within 2.1 standard errors of 1. Leakage at the reference values gives 8.5 ± 0.9 times the matched control at d = 7 (11.3 times the static reference), and 3.1 to 18.5 across the sweep.

## 14. The equator covariance is an error of the pulse step, 25 December 2026

An internal review on 24 December 2026 re-analyzed the raw records without sight of the earlier conclusions. It changes the reading of the main lag-1 result and corrects several numbers. Every analysis in this section was chosen after seeing the data. No new data were taken, and no pre-registered statistic or reading changes its value. The numbers come from these saved outputs:

- `analysis/cloud_run_step_angle.json`: angle dependence, equator against poles, step context.
- `analysis/cloud_run_main_recheck.json`: checks of the October main run.
- `analysis/cloud_run_leak_onset.json`: leak onsets corrected for false flags.
- `analysis/cloud_run_eig_systematics.json` and `instrument_derived.json` in each November run directory: eigenstate limits and T1.
- `analysis/qec_memory_impact.json`: the corrected repetition-code simulation.

### 14.1 What is withdrawn

The statement that the clean lag-1 covariance of superposition readouts is readout memory is withdrawn (Sections 6, 7, 8, 9 and 10.3, in part repeated in Section 13). The measured covariances stand. What produces them is an error of the two sx pulses before each readout that depends on their relative phase phi.

The argument is short. Let T(phi) be half the difference of the mean outcome after a "0" and after a "1"; an ideal chain gives T = -cos(phi). If each of the two pulses acts as one fixed linear map on the qubit and its environment, T contains only a constant, cos(phi) and sin(phi), whatever the readout or the environment remembers. A second harmonic therefore requires that a pulse's action depends on its phase relative to the other pulse, or coherence with a third level. An error of the form D sin^2(phi) has a cos(2 phi) coefficient of -D/2, is largest for equal superpositions, and vanishes for flips and repeats.

### 14.2 Evidence

1. **The October angle scan contains the second harmonic.** The cos(2 phi) coefficients in B0 reach +0.0040 on qubit 11 and -0.0035 on qubit 109 (zero on all six qubits: chi^2 = 470 for 6). They follow -D_clean/2 from the separate run T0 with a slope of 1.03 ± 0.06. Orders 3 and 4 are consistent with zero. The one-step effect at the poles is below 0.001 on every qubit.
2. **On ibm_fez the equator and the poles disagree.** With fixed pulse maps, D equals the mean of the repeat and flip transfers. In E0 the difference is +0.0032, +0.0049, +0.0035 and +0.0052 on qubits 124, 144, 6 and 59 (14 to 22 standard errors) and -0.0020 on qubit 50 (9 standard errors). E0R repeats all five.
3. **Two forms of memory are excluded directly.** A readout that repeats or inverts its report would lose half its covariance on pairs whose second readout the flips verify; the measured loss, in units of that prediction, is 0.02 ± 0.06 on ibm_fez and -0.06 ± 0.12 on ibm_kingston. A persistence that acts only between two equator readouts predicts no covariance after a flip step; on qubits 124, 144, 6 and 59 it is +0.0049 ± 0.0002 after a flip and +0.0048 ± 0.0001 after a balanced step.

Limits of this reading:

1. **The cause is not established.** A field of the first pulse that persists under the second is the leading candidate, and interference between closely spaced pulses is known on an IBM processor (Vezvaee et al., arXiv:2407.14782) and elsewhere (Hyyppä et al., arXiv:2402.17757). A scan of a gap between the two pulses would test it.
2. **On ibm_fez part of the covariance is also present at the poles,** 36% to 41% of D on qubit 6. Simulated leakage and relaxation explain only part of it. No angle scan was run on ibm_fez.
3. **The argument has assumptions.** It assumes pulses that do not depend on their absolute phase, and memory that acts linearly on the state.

For the completions, the after-flip result in evidence item 3 bounds the detector-anchored one: as the whole carrier of the equator covariance on the four ibm_fez qubits, it is excluded. This holds for the construction of the theory note only, assumes that no conventional angle dependence cancels a persistence signal, and is not a test of superdeterminism in general. The limits of Section 3 are unchanged.

### 14.3 Leakage, corrected for false flags

A check can read "1, 1, 1" without leakage, through two relaxations or one misread flip. Such false flags are 3% to 47% of flagged checks at the short period in T0 and G0 and 7% to 69% at 5.4 µs. A likelihood fit that includes them gives the onset per step:

1. From the short to the 5.4 µs period the onset changes by factors of 0.89 to 3.4 per qubit, where leakage per step alone would give 1 and leakage in proportion to time 3.8 to 3.9.
2. It rises beyond 3 standard errors in two estimators on eight of the twelve October qubits, and on six of them also beyond the 14% scatter between runs. Qubits 154, 89 and 124 show no significant rise.
3. Leaked states last 23 to 88 µs on average at the short period. A qubit that ends one shot leaked starts the next one leaked with a pooled probability of 14.5% ± 0.6% in T0, 5.1% ± 0.7% in G0, 3.6% ± 0.1% in E0 and 7.4% ± 0.3% in E0R. The assumption that each shot starts unleaked (Sections 7 and 9) holds only approximately.

### 14.4 Eigenstate readouts

1. **Limits with systematics.** The fitted one-step terms stay below 3e-4. Including the misfit and the spread among model variants and masks, the 3-sigma limits are 1.4e-3 for |0> and 0.9e-3 for |1>, both set by qubit 23. On the other qubits they are at most 1.2e-3 and 7.3e-4. This rule was chosen after the data. On qubit 6, m1 = +0.6e-4 remains at 4.2 standard errors with both runs combined; it is not read as memory, because a difference between keep and flip steps would look the same.
2. **T1 in the chain.** The earlier formula used one full period for a decay probability that did not cover it. The decay per period is 1.2% to 2.5%, a T1 of 55 to 118 µs, 0.45 to 0.84 of the calibration values.
3. **Misreads of |1>.** On qubits 124, 6, 50 and 132 at least 93% of them change the state. Decay during the readout is 79% to 85% of the misreads on 124 and 132, 58% to 59% on 50 and about half on 6, with failed flips as most of the rest.
4. **Heralding (Section 12).** The pre-registered verdict stands as recorded. Of qubit 6's 0.95 points, the herald accounts for 0.16 and a difference between two jobs for 0.79 ± 0.09. Within the same shots, heralding lowers e0 and e1 alike, by 0.14 ± 0.01 points.

### 14.5 Repetition-code simulation

`analysis/qec_memory_impact.py` gave its decoder data errors in the final layer, where the simulation has none. With the graph corrected:

1. Leakage at the reference values multiplies the logical error rate by 7.4 ± 0.1 at d = 7 against the rate-matched control (8.5 ± 0.9 before), and by 2.9 to 16 across the variations of rate and episode length.
2. A readout memory of 0.4% changes it by at most 3% for d rounds with reset and by at most 9% in all cases simulated.
3. A decoder that knows the leakage rates lowers the reference factor to 0.87 at 7 rounds and 1.9 at 70.
4. The onsets measured per qubit give factors of 2.4 to 7.9 for a 1.4 µs round if leakage is equally likely from |0> and |1>, and 1.3 to 2.6 if most of it comes from |1>.

The model has no two-qubit gate errors and no leakage of data qubits.
