# Results

## Evidence policy

The numbers below are copied exactly into compact provenance JSON files from saved artifacts in the original research workspace. SHA-256 values in those files allow an independent holder of the original workspace to verify the extraction. Raw recordings, predictions, and trained models are deliberately absent from this portfolio export.

## Presence evaluation

The selected model split is `session_aware_split`. Its held-out presence evaluation recorded no session leakage.

| Metric | Exact value |
| --- | ---: |
| Accuracy | 0.9888038548752834 |
| Precision | 0.9828336003662165 |
| Recall | 0.9990693345742205 |
| F1 | 0.9908849659628476 |
| False occupied rate | 0.02719361856417694 |
| False empty rate | 0.0009306654257794323 |

## Occupied-cell localisation evaluation

The selected location split is class-covered and session-aware. Its saved evidence records no session leakage and marks the evaluation as valid.

| Metric | Exact value |
| --- | ---: |
| Exact-cell accuracy | 0.663031129288798 |
| Adjacent-cell accuracy | 0.718700295387412 |
| Macro F1 | 0.6217210306573684 |
| Weighted F1 | 0.6289015693318163 |
| Mean Manhattan cell error | 0.7909566007725517 |
| Median Manhattan cell error | 0.0 |

The audited dataset summary records 16,293 rows, 355 features, 2.0-second windows, and a 0.5-second step. A separate session audit records 32 sessions: 29 OK and 3 suspicious. “Suspicious” is an audit status, not successful experimental evidence.

Full extracted evidence: [ML session-aware metrics](../results/ml_session_aware_metrics.json).

## Random-window leakage caveat

The same saved metrics artifact records random-window localisation exact-cell accuracy of 0.9946511627906977. However, session leakage is explicitly detected for both presence and location in that split because windows from the same sessions occur on both sides of the split. It is retained only to explain the evaluation choice and is not reported as final generalisation performance.

## RTI tuning case study — Cell 16

One tuning experiment used physical Cell 16 as ground truth and evaluated 384 candidate configurations over 62 valid frames.

| Configuration | Exact-cell accuracy |
| --- | ---: |
| Basic | 19.35483870967742% |
| Best tuned | 77.41935483870968% |

This is a Cell 16-specific case study. It does not show a global system improvement from 19.35% to 77.42% and must not be interpreted as overall localisation accuracy.

Full extracted evidence: [Cell 16 RTI tuning summary](../results/rti_cell16_tuning_summary.json).

![Cell 16 basic and tuned RTI heat-map comparison](../results/figures/rti_cell16_basic_vs_tuned.png)

## Scope of interpretation

All reported results come from the controlled project environment. They do not establish performance across arbitrary rooms, layouts, people, or radio conditions.
