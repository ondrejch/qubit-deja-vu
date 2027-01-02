# Pre-registration record

The designs and analysis code were developed in the author's private repository and committed there before each run's data existed. The commit hashes below refer to that private repository, and the author can show them on request. Job creation times come from IBM's job metadata in each run's `job.json`.

| Design fixed | Private commit, time (UTC) | First IBM job created (UTC) |
|---|---|---|
| Pilot and main run (`notes/CLOUD_RUN_DESIGN.md`, analysis code) | 85a36c6, 2026-10-15 18:43:44 | pilot 18:44:32; main 19:28:34 (rejected by IBM), rerun as a batch 19:55:28 |
| Leak-tagged follow-up (`notes/CLOUD_RUN_FOLLOWUP_DESIGN.md`, Sections 1 to 8) | 992b41a, 2026-10-15 22:07:52 | 22:11:45 |
| ibm_fez add-on (Section 9) | d501525, 2026-10-16 03:08:22 | 03:08:35 |
| Paid ibm_fez repeat (Section 10) | 54ddcf2, 2026-10-16 03:14:07; adjusted before data in b5bd8ec, 03:31:48 | 03:31:55 (cancelled at the cost limit), rerun 03:37:29 |
| Eigenstate run E0 on ibm_fez (next-window design note, Section 2G) | ed166a4, 2026-11-03 00:52:56; failure handling changed after an outside code review in 693e4f4, 2026-11-19 17:31:46 | 2026-11-19 17:33:43 |
| Repeat E0R with the in-chain reading as primary (Section 2H) | 2dbca4f, 2026-11-19 18:31:02 | 2026-11-19 18:37:33 |
| Heralded assignment calibration AH (Section 2I) | 8be925d, 2026-11-19 23:05:32 | 2026-11-19 23:34:03 |

The design note for the November runs (sections 2G to 2I) is kept in the private repository with the commits above and can be shown on request; `notes/CLOUD_RUN_RESULTS.md` Sections 10 to 12 summarize the runs.

## Analyses that were not pre-registered

These were chosen after seeing data and are labeled exploratory in the results note:

| Analysis | Script | Results note |
|---|---|---|
| Lag spectrum, run lengths, flip failures | `analysis/cloud_run_diagnostics.py`, `analysis/cloud_run_main_recheck.py` | Section 4 |
| Leakage model | `analysis/cloud_run_leakage.py` | Section 6 |
| Decomposition of the heralded calibration | `analysis/cloud_run_eig_systematics.py` | Section 12 |
| Memoryless-instrument fit of the eigenstate readouts, and its systematics | `analysis/cloud_run_eig_instrument.py`, `analysis/cloud_run_eig_systematics.py` | Section 13 |
| Angle dependence of the pulse step | `analysis/cloud_run_step_angle.py` | Section 14 |
| Leak onsets | `analysis/cloud_run_leak_onset.py` | Section 14.3 |

The model, synthetic tests and reading rule of the instrument fit were committed in 66ef280 (2026-11-20 15:20:56 UTC) before the fit was applied to the records in 7a0b555 (15:33:43 UTC).

## Deviations from the pre-registered analysis

The results note uses a different analysis from the pre-registered one in four places. Section 15 there gives the reason and the pre-registered output for each:

1. The pooled angle fits of B0 and P0 give each qubit its own harmonic background (private commit 0095d49).
2. The dependence of leakage on delay is taken from fitted onsets instead of the raw fraction of leaked checks.
3. The eigenstate reading of E0, which takes its assignment errors from AS, is not used.
4. The primary eigenstate reading of E0R (`analysis/cloud_run_eig_drift.py`) is not used. The same script's output for E0 was exploratory.
