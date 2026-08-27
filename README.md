# Lensless Radio Tomography with ESP32

Camera-free indoor presence and coarse location estimation using ESP32 RSSI links, Radio Tomographic Imaging (RTI), and supervised machine learning.

## What it does

Six ESP32-WROOM-32 nodes exchange ESP-NOW beacons. Each receiver forwards directed node-to-node RSSI measurements to a host over UDP. The host compares windowed RSSI against an empty-room baseline, reconstructs a 4 x 4 RTI heat map, and can apply Random Forest models for presence and occupied-cell classification. Matplotlib provides local visualisation.

This repository is a curated source export. It includes synthetic sample data and compact result evidence, but excludes private recordings and trained model files.

## System architecture

```mermaid
flowchart LR
    A[6 ESP32 nodes] --> B[30 directed ESP-NOW RSSI links]
    B --> C[UDP host logger]
    C --> D[Baseline comparison and windowing]
    D --> E[RTI reconstruction]
    E --> F[Random Forest presence and location]
    F --> G[Local Matplotlib visualisation]
```

## Hardware and experiment

- Six ESP32-WROOM-32 nodes
- 30 directed, non-self ESP-NOW RTI links
- 2 m x 2 m controlled monitored area
- 4 x 4 reconstruction grid (16 cells)

The implemented sensing path is RSSI-based, not CSI-based.

## Results

### Session-aware held-out evaluation

| Task | Metric | Result |
| --- | --- | ---: |
| Presence | Accuracy | 98.88% |
| Presence | Precision | 98.28% |
| Presence | Recall | 99.91% |
| Presence | F1 | 99.09% |
| Localisation | Exact-cell accuracy | 66.30% |
| Localisation | Adjacent-cell accuracy | 71.87% |
| Localisation | Macro F1 | 62.17% |
| Localisation | Weighted F1 | 62.89% |
| Localisation | Mean Manhattan cell error | 0.791 |

Presence and location session leakage were both recorded as false for the selected split, and the location evaluation was marked valid. Random-window localisation was much higher (99.47% exact-cell), but both random-window evaluations detected session leakage, so that split is not used as headline generalisation evidence. These results come from the controlled project environment and do not establish performance in arbitrary rooms or populations.

### RTI tuning case study — Cell 16

For one physical Cell 16 experiment, basic exact-cell accuracy was 19.35% and the best tuned configuration achieved 77.42%. This is a cell-specific tuning case study, not an overall RTI localisation result.

Exact values and source hashes are in [the result provenance files](results/). See [Results](docs/results.md) for interpretation.

## Quick start

The demonstration below uses only the included synthetic samples. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python -m host.processing.baseline `
  --input data/samples/sample_baseline_clean.csv `
  --output outputs/sample_baseline.json `
  --min-samples 1

python scripts/run_replay.py `
  --input data/samples/sample_live_clean.csv `
  --baseline outputs/sample_baseline.json `
  --geometry config/nodes.json `
  --output outputs/sample_replay.jsonl `
  --window-seconds 2 `
  --min-active-links 1

python -m pytest
pytest
```

Add `--show-ui` to the replay command to open the local heat-map view. The sample run demonstrates data flow only; it does not reproduce the reported research metrics.

## Firmware configuration

The firmware is an ESP-IDF project under `firmware/esp32_node/esp32node`. Configure each device through ESP-IDF Kconfig:

```powershell
cd firmware/esp32_node/esp32node
idf.py menuconfig
```

Set a unique node ID, local Wi-Fi credentials, UDP logger host address, and port under **RTI ESP32 Node Configuration**. The committed defaults are placeholders. ESP-IDF writes local values to `sdkconfig`, which is ignored and must never be committed.

## Repository structure

```text
config/       Node geometry and grid configuration
data/         Synthetic samples and an ML manifest template
docs/         Current architecture, results, reproducibility, and privacy notes
firmware/     ESP-IDF firmware for the ESP32 nodes
host/         Logging, preprocessing, RTI, ML inference, and visualisation code
results/      Compact provenance JSON and safe generated figures
scripts/      Logging, replay, audit, training, and analysis entry points
tests/        Synthetic unit and integration tests
```

## Privacy and ethics

The sensing algorithm uses infrastructure-node RSSI measurements; camera and audio are not algorithm inputs. It estimates presence and coarse cell location, not identity. This is therefore camera-free, privacy-oriented sensing—not a claim that every deployment is anonymous or risk-free. Node transmitter/receiver IDs remain part of the technical data.

Separate photos and video used to document development were excluded, along with raw recordings, full ML datasets, and trained models. See [Data and privacy](docs/data-and-privacy.md).

## Limitations

- Controlled, single-room project experiment
- Single-person presence and coarse cell-localisation scope
- RSSI is environmentally dependent
- Spatial resolution is limited to a 4 x 4 grid
- Session-aware evaluation is stronger evidence than random-window evaluation, but still comes from the project environment
- No claim of production-grade tracking or identity recognition
- RSSI-based implementation; no CSI acquisition is implemented

More detail is available in [Architecture](docs/architecture.md), [Results](docs/results.md), and [Reproducibility](docs/reproducibility.md).
