# Reproducibility

## Reproducible from this repository

The included synthetic CSV samples exercise the following path without private research data:

1. Parse logger-format clean RSSI records.
2. Build an empty-room per-link baseline.
3. Window a synthetic live recording and calculate RSSI change.
4. Reconstruct RTI frames on the configured 4 x 4 grid.
5. Write replay frames to JSONL.
6. Run the complete synthetic unit/integration test suite.

Use the commands in the root [README](../README.md). The generated `outputs/` directory is ignored by Git.

## Not reproducible from this repository alone

The reported session-aware ML metrics, dataset audit, and Cell 16 RTI tuning case study require original recordings and saved research artifacts that were deliberately excluded for privacy and repository-size reasons. The compact files under [results](../results/) preserve exact selected values and SHA-256 provenance, but they are not substitutes for the original datasets.

Trained joblib models are also excluded. Training or ML inference requires trusted locally generated model artifacts. Never load untrusted joblib/pickle files.

## Verified clean environment

Validation used a fresh virtual environment outside the repository on Windows:

- Python 3.10.6
- pip 26.2.1
- NumPy 2.2.6
- Matplotlib 3.10.9
- pandas 2.3.3
- pytest 9.1.1
- scikit-learn 1.7.2
- joblib 1.5.3
- SciPy 1.15.3

The complete tested dependency set is recorded in [requirements-lock.txt](../requirements-lock.txt). `requirements.txt` remains the concise direct-dependency list.

## Validation results

The synthetic quick start generated both `outputs/sample_baseline.json` and `outputs/sample_replay.jsonl` successfully.

| Command | Collected | Passed | Failed | Warnings | Duration |
| --- | ---: | ---: | ---: | ---: | ---: |
| `python -m pytest -ra` | 241 | 241 | 0 | 36 | 27.98 s |
| `pytest -ra` | 241 | 241 | 0 | 36 | 28.72 s |

All 36 warnings came from synthetic single-class confusion-matrix cases in scikit-learn. The previously observed Matplotlib “more than 20 figures” warning was removed by closing figures in the UI test fixture after each test; production visualisation behaviour was not changed.

`pytest.ini` adds the repository root to Python's import path so the direct `pytest` executable and `python -m pytest` behave consistently.
