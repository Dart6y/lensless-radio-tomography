# Architecture

## Sensing and transport

The system uses six ESP32-WROOM-32 nodes. Firmware assigns each node an integer ID and uses a time-slotted schedule to broadcast ESP-NOW beacons. Receive metadata supplies RSSI for each directed transmitter-to-receiver observation. With six nodes, excluding self-links, the RTI mesh has 6 x 5 = 30 directed links.

The same ESP32 station connection is used to forward JSON records to a host UDP logger. Each RTI record contains transmitter ID, receiver ID, RSSI, sequence number, and node timestamp. `rx=0` is reserved by the firmware for an AP-RSSI proof-of-life record and is not treated as a directed node-to-node RTI link.

Firmware configuration is provided through ESP-IDF Kconfig. Per-device credentials and addresses belong only in the ignored local `sdkconfig`.

## Host pipeline

```text
ESP-NOW beacons
  -> receive-side directed RSSI
  -> UDP JSON forwarding
  -> validated clean CSV logging
  -> empty-room per-link baseline
  -> fixed/overlapping time windows
  -> RSSI change and link-quality preprocessing
  -> RTI weight matrix and regularised reconstruction
  -> presence score and 4 x 4 heat map
  -> optional Random Forest presence/location inference
  -> local Matplotlib display or JSONL output
```

`host/logger/wifi_logger.py` is the active logger. It validates packets, tracks sequence gaps/duplicates, writes raw and clean records at runtime, rotates files, and exposes clean records to live visualisation callbacks. The historical `session_manager.py` and `udp_logger.py` files were zero-byte, unreferenced stubs and are not included in this export.

## Baseline and RTI

`host/processing/baseline.py` calculates per-directed-link RSSI mean, count, spread, and time range from an empty-room clean CSV. Preprocessing groups records into time windows, compares current RSSI with the baseline, and can use absolute or baseline-standardised change plus optional baseline-variance link weighting and temporal smoothing.

`config/nodes.json` defines a 2 m x 2 m area, a 4 x 4 grid, and six node coordinates. Geometry code builds link-to-cell weights from the configured node paths. Reconstruction uses regularised inversion to map the window's directed-link changes to a 16-cell heat map.

## Machine learning and display

The training workflow builds window-level features from RSSI/link statistics and RTI-derived values. The saved training evidence identifies Random Forest models for binary presence and, for occupied windows, cell classification. Runtime loading is optional: the RTI replay works without trained model files, while ML inference requires locally generated trusted model artifacts.

The Matplotlib interface displays local heat maps and optional presence/location overlays. It is a desktop research visualisation rather than a remote tracking service.
