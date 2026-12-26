# What changed compared to my thesis code

My master's thesis ("Adaptive NOMAD: Self-Supervised Anomaly Detection in Streaming
Data", FAU Erlangen-Nürnberg and Fraunhofer ISST, 2026) was written with one large
Jupyter notebook. When I reviewed that code later, I found problems that made the
reported numbers too optimistic. This repository is a clean re-implementation that
fixes them. The thesis itself is unchanged; the numbers here replace it as my
current, honest result.

## A. The model must not see the answers

| # | Problem in the thesis code | Fix in this repo | Where |
|---|---|---|---|
| 1 | Test labels (`y_test == 0`) chose the rows the model learned from | Pseudo-labels: a row is learned only if the model itself sees no alarm now, no alarm in the last 50 rows, and a score below the threshold | `detector.py` `StreamingDetector.learn` |
| 2 | NOMADo "benign guard" used labels to delete false alarms on benign rows only | Removed. The fusion never sees labels | `detector.py` `FusionDetector` |
| 3 | The NOMADs attack bank was taken from the test set and stayed in it | Bank rows come from the first 10% of each attack file of the known devices; test attacks only from the rest | `stream.py` |
| 4 | Thresholds were calibrated on the benign test rows | Separate split: 70% train, 10% calibration, 20% test (in recorded order) | `stream.py`, `calibrate.py` |

## B. The adaptive parts must really adapt

| # | Problem | Fix | Where |
|---|---|---|---|
| 5 | The new L_K was overwritten with the old value at once ("L_K change +0.00%") | The reference level is really updated (shift tracking, bounded to 0.1x to 10x) | `detector.py` |
| 6 | Updates ran after the whole stream was scored, so they could not change any result | One online loop: score a batch of 512, decide row by row, learn, then score the next batch | `detector.py` `run` |
| 7 | Automatic gamma tuning multiplied gamma by 1.02 per row until it overflowed (NaN) | Removed; gamma is fixed | `scorers.py` |
| 8 | The sliding window buffer never updated FAISS ("adaptations: 0") | Safe rows are added to the FAISS normal index; the oldest added rows are removed | `detector.py` `end_batch` |
| 9 | The threshold was recalculated every row; the ADWIN drift flag was only plotted; ADWIN also saw attack scores | Threshold changes only when ADWIN detects drift; ADWIN only sees scores of safe rows | `detector.py`, `adwin.py` |
| 10 | NOMADo reused NOMAD and NOMADs objects that were already changed by earlier runs | Every run starts from a fresh copy (`clone()`) of the fitted scorer | `experiment.py` |
| - | NOMADs had no reference level, so its "incremental learning" did nothing | Both scorers use the same offset form `D_t = r_t - c`, so both can adapt | `scorers.py` |

## C. The test must be fair

| # | Problem | Fix | Where |
|---|---|---|---|
| 11 | Stream = all benign rows, then all attack rows, randomly shuffled; 82% attacks, so "always alarm" already had F1 0.90 | Mostly normal traffic with short attack episodes (about 15% attacks); recorded row order kept | `stream.py` |
| 12 | No real concept drift in the normal traffic | Normal model trained on devices 1 to 5 only; devices 6 to 9 join in the middle of the stream | `stream.py` |
| 13 | "Before vs after" plots cut one run at 25% / 30% of the stream | Ablation study on the same stream: static, +threshold, +incremental, full | `experiment.py` |
| 14 | One run, no baseline | Always-alarm baseline, PR-AUC, detection delay, FAR before and after the drift, 3 seeds (mean ± std) | `metrics.py` |

## D. Smaller fixes

| # | Problem | Fix |
|---|---|---|
| 15 | Static NOMAD needed 3 alarms in a row after a resetting CUSUM, so recall was about 0.0005 | Removed; all models use the same score smoothing and hysteresis |
| 16 | Very large feature values after scaling (autoencoder loss about 10^8) | Signed log `sign(x) * log(1 + abs(x))` before RobustScaler, then clipping |
| 17 | The NOMADs threshold calibrated to 0.0000 | Minimum threshold (`min_threshold`) |
| 18 | Dead code, duplicate tables, Windows paths, overstated print messages | Clean package, one config file, tests |

## Found in the first run on real data (seed 0, development run)

| Problem | Fix |
|---|---|
| Tracking the **mean** normal score for L_K fed itself: a higher L_K let higher-scoring rows count as safe, which raised L_K again, until it hit the 10x bound (+900%) and NOMAD missed the last attacks | L_K is now an **online quantile**: it keeps the share of safe rows above L_K equal to the share on the calibration rows. This corrects itself |
| Most false alarms of NOMADs came right after attacks: the smoothed score was huge and needed about 100 rows to fall | The evidence of one row is capped at 5 x threshold before smoothing. The alarm now ends a few rows after an attack, and single strange rows no longer raise an alarm |
| NOMADs has no useful reference level (normal rows are far below it), so its "incremental learning" only added noise | Incremental learning is switched off automatically when almost no calibration row lies above the reference level |
| NOMADo cross-teaching taught almost every row, because the rule depended on the very small NOMADs threshold | NOMADs may only teach a row whose raw score is below the median of the normal calibration rows |
| The overall FAR hid that the drift hit only some devices (one new device had 10.9% false alarms) | New metrics: FAR on new devices, FAR of the worst device, a FAR table per device and a detection table per attack episode |
| The ablation was only cumulative | Added `only_incremental` and `only_buffer` |

Seed 0 was used for these development runs. The reported results use seeds 1, 2 and 3.

## New (not in the thesis)

* **Cross-teaching in NOMADo** (`full+cross_teach`): when the attack-aware NOMADs is
  very sure a row does not look like an attack, NOMAD may learn it as normal, even
  while NOMAD still raises an alarm. Without this, a detector that alarms on all rows
  of a new device never sees "safe" rows and can never learn the new normal traffic.
* **Small differences from the thesis text**, written down so nothing is hidden:
  the score is smoothed with an EWMA for all models (the thesis static baseline used
  CUSUM), NOMADo margins are relative to each threshold, `(s - h) / h`, instead of a
  robust z-score over the whole stream (that would use future data), and the new
  threshold after a drift is scaled by the change in the mean normal score.

## Part 2: LLM triage assistant (new)

* `src/nomad_copilot/copilot/` builds label-free alerts from the detector alarms, retrieves
  knowledge notes with FAISS, asks a local Ollama model for a JSON answer and scores it.
* The "normal" comparison of an alert uses only earlier, non-alarmed rows of the same device.
* Labels are written to a separate `truth.json` and only read by the evaluation.
* A rule baseline and an LLM-without-notes mode are scored on the same alerts, so the value of
  the LLM and of RAG can be measured.
* The fake test data now uses the real N-BaIoT column names.
* New tests in `tests/test_copilot.py` (no labels in alerts, no look-ahead, robust JSON parsing,
  retrieval, end-to-end run with a fake LLM).

### After the first check on 3 real alerts

* The LLM with notes called two real floods "false alarms". The retriever had found general
  notes instead of the flood notes, and the "normal mode change" note was used to explain away
  a 1,500x rise in packets. Fixes: the search text now uses the same plain words as the notes,
  each change is labelled small / clear / strong / extreme, two notes now say that a 100x rise
  is not a normal mode change, and the response playbook is no longer retrieved.
* These 3 check alerts are never scored (like seed 0 in Part 1).

### Safety rule (after the seed 1 results)

* New `apply_safety_rule`: an alert with an extreme packet count rise (100x or more) that both
  detectors agree on (90% or more of its rows) is never dismissed. Plan written before the test:
  `docs/safety_rule_plan.md`. It is tested on seed 2 alerts, which nothing was tuned on.
* `run_experiment.py --save-arrays-seed` and `run_copilot.py --dev-alerts` for the seed 2 test.
* Seed 2 result: the rule turned the two dismissed floods into attacks and changed no false alarm.
