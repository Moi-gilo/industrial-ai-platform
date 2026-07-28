# Signal Anomaly Detection
Industrial AI Platform

           ↓

+-------------------------------+
| Data Layer                    |
+-------------------------------+

           ↓

+-------------------------------+
| Analytics Layer               |
+-------------------------------+

           ↓

+-------------------------------+
| AI Layer                      |
+-------------------------------+

           ↓

+-------------------------------+
| Decision Layer                |
+-------------------------------+

           ↓

+-------------------------------+
| Application Layer             |
+-------------------------------+

           ↓

Business Scenarios

├── Bearing
├── Oilfield
├── Metro
├── Manufacturing



## Project Overview

This project is an Industrial AI application for bearing fault diagnosis.

The current goal is to prepare a reliable, leakage-aware windowed dataset for future bearing fault classification models.

---

## Current Version

Version: V0.5

- CWRU manifest containing 16 recordings

- CWRU MAT file loader

- Signal quality validation

- Fixed-length signal windowing

- Window dataset and metadata construction

- Load-based train, validation, and test splitting

- 12 automated tests

- Ruff linting and formatting checks

## Dataset Configuration

 -  Input: 12 kHz drive-end vibration signals
 -  Output labels: normal, inner race, ball, outer race
 -  Window size: 2048 samples
 -  Stride: 1024 samples
 -  Source files: 16 MAT files
 -  Generated windows: 3065
 -  Training loads: 0 HP and 1 HP
 -  Validation load: 2 HP
 -  Test load: 3 HP

## Project Structure

```
signal-anomaly-detection/
│
├── data/
├── docs/
├── Engineering Journal/
├── models/
├── notebooks/
├── outputs/
├── reports/
├── src/
├── tests/
├── main.py
└── README.md
```

---

## Technologies

- Python
- Pandas
- Matplotlib
- VS Code
- NumPy
- SciPy
- Pytest
- Ruff
---

## How to Run

```powershell
python -m pytest -v

python -m ruff check src/loaders/cwru.py src/preprocessing/signal_quality.py src/preprocessing/windowing.py src/datasets tests

python -m ruff format --check src/loaders/cwru.py src/preprocessing/signal_quality.py src/preprocessing/windowing.py src/datasets tests

python -m src.datasets.splitting
```

---

## Data Limitations
- Faults are artificially introduced.

- The data were collected from laboratory equipment.

-  Creating more windows does not create more independent experiments.

-  The current load-based split evaluates cross-load generalization but does not fully represent cross-equipment generalization.

- Because the normal recordings are longer, class imbalance must be handled during modelling.

## Development Roadmap

- Foundation Learning
v0.2 completed
v0.5 completed
v0.8
v1.0
v1.5
v2.0
v2.5