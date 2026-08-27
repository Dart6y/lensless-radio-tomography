# Data and privacy

## Sensing data

The implemented algorithm operates on RSSI measurements between fixed ESP32 infrastructure nodes. Records include transmitter and receiver node IDs, RSSI, sequence/timing fields, and host logging metadata. Camera and audio data are not inputs to the sensing algorithm. The output is presence and coarse occupied-cell location, not identity.

“Camera-free” and “privacy-oriented” describe the sensing modality; they are not guarantees of anonymity or safety in every possible deployment. Network metadata and inferred occupancy can still be sensitive and should be governed appropriately.

## Included

- Synthetic clean baseline and live CSV samples
- Node geometry and source code
- An ML manifest schema template
- Compact, hash-provenanced metric summaries
- Two generated figures containing no people, room imagery, credentials, or personal information
- Synthetic unit and integration tests

The sample/test source IP fields use RFC 5737 documentation addresses.

## Deliberately excluded

- Original Git history
- Local virtual environments, caches, logs, and build output
- Local ESP-IDF `sdkconfig`, including Wi-Fi credentials and host configuration
- Raw `wifi_sensing_logs` sessions and generated processing output
- Experiment photos and video, including images of people, screens, and the room
- Full ML CSV datasets and prediction exports
- Trained `.joblib` models
- Bulk RTI frames, comparisons, tuning sweeps, and generated report directories
- Local environment files, private keys, certificates, and editor settings

These exclusions keep the portfolio repository reviewable without turning it into a mirror of the private research workspace.

## Model artifact safety

ML inference uses joblib/pickle-based loading. Those formats can execute code during deserialisation and are not safe for untrusted files. Load only models generated locally from trusted code and data. No trained joblib model is included here.

## Reproducing research results

The included synthetic samples reproduce the baseline-to-replay software path, not the published evaluation. Reproducing the reported ML and Cell 16 results requires the excluded original recordings and research artifacts under appropriate access controls.
