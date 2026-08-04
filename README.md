# Industrial Bearing Fault Diagnosis

An industrial AI project for vibration-based bearing fault diagnosis.

The project currently implements a leakage-aware offline machine-learning pipeline for vibration-based bearing fault diagnosis using the Case Western Reserve University Bearing Data Center dataset.

## Project Status

Current milestone: **V1.0 – Machine-Learning Baselines**

The project can currently:

- Load CWRU MATLAB vibration files.
- Validate raw signal quality.
- Divide long signals into overlapping windows.
- Construct aligned window-level metadata.
- Split complete motor-load groups to reduce data leakage.
- Extract validated time-domain and frequency-domain features.
- Prepare explicit train, validation, and test model inputs.
- Train Dummy, Logistic Regression, and Random Forest classifiers.
- Compare models using accuracy, balanced accuracy, and macro-F1.
- Generate confusion matrices and per-class classification reports.
- Retrain the selected model using the combined training and validation data.
- Evaluate the final model on the previously untouched test load.
- Save and reload the fitted model together with its feature and signal-processing metadata.
- Run automated tests and code-quality checks.

## Data Pipeline

```text
CWRU MAT Files
      ↓
MAT File Loader
      ↓
Signal Quality Validation
      ↓
Overlapping Window Construction
      ↓
Window-Level Metadata
      ↓
Load-Based Dataset Splitting
      ↓
Time-Domain Features
      ↓
FFT and Frequency-Domain Features
      ↓
Feature Quality Validation
      ↓
ML-Ready Feature Dataset
      ↓
Train / Validation / Test Model Inputs
      ↓
Dummy, Logistic Regression, and Random Forest
      ↓
Validation-Based Model Comparison
      ↓
Final Logistic Regression Training
      ↓
Held-Out Test Evaluation
      ↓
Versioned Joblib Model Artifact
```

## Dataset Configuration

| Item | Configuration |
|---|---|
| Dataset | CWRU Bearing Dataset |
| Sensor position | Drive end |
| Sampling rate | 12 kHz |
| Source recordings | 16 |
| Window size | 2048 samples |
| Stride | 1024 samples |
| Generated windows | 3065 |
| Training loads | 0 HP and 1 HP |
| Validation load | 2 HP |
| Test load | 3 HP |

The output labels are:

- `normal`
- `inner_race`
- `ball`
- `outer_race`

The original MAT files are stored locally under `data/raw/cwru/` and are excluded from Git.

## Leakage-Aware Splitting

Overlapping windows from the same source recording are strongly related.

Randomly splitting individual windows could place windows from the same recording in both training and test sets, producing overly optimistic results.

This project therefore assigns complete motor-load groups to different splits:

```text
0 HP and 1 HP → training
2 HP          → validation
3 HP          → test
```

The current split contains:

| Split | Number of windows |
|---|---:|
| Training | 1414 |
| Validation | 824 |
| Test | 827 |

## Extracted Features

Each signal window is converted into 12 numerical features.

### Time-Domain Features

- Mean
- Standard deviation
- Root mean square
- Peak-to-peak amplitude
- Absolute peak
- Skewness
- Pearson kurtosis
- Crest factor

### Frequency-Domain Features

- Dominant frequency
- Spectral centroid
- Spectral bandwidth
- Normalized spectral entropy

Before the FFT is calculated, each window is mean-centered and multiplied by a Hann window to reduce DC interference and spectral leakage.

## Feature Quality Results

The complete CWRU feature pipeline currently produces:

```text
Rows:                 3065
Numerical features:     12
Missing values:          0
Infinite values:         0
Constant features:       0
Window IDs aligned:   True
```

Initial descriptive analysis shows meaningful differences between normal and faulty conditions.

For example:

| Label | Median RMS | Median kurtosis | Median spectral centroid |
|---|---:|---:|---:|
| Normal | 0.0658 | 2.8871 | 882.22 Hz |
| Ball | 0.1443 | 2.8909 | 3036.51 Hz |
| Inner race | 0.2961 | 5.4209 | 2762.32 Hz |
| Outer race | 0.5858 | 7.7417 | 3249.75 Hz |

These descriptive differences were subsequently evaluated using the load-based validation and test protocol described in the machine-learning results below.

## Machine-Learning Results

Three baseline classifiers were trained using the 0 HP and 1 HP load groups and compared using the 2 HP validation group.

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| Dummy classifier | 0.5728 | 0.2500 | 0.1821 |
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 |

Logistic Regression was selected because it achieved the same validation performance as Random Forest while providing a simpler, lighter, and more interpretable model.

After model selection, Logistic Regression was retrained using the combined training and validation data:

```text
Final training windows: 2238
Held-out test windows:    827
Test motor load:          3 HP
```

Final test results:

| Metric | Result |
|---|---:|
| Accuracy | 1.0000 |
| Balanced accuracy | 1.0000 |
| Macro-F1 | 1.0000 |

All four classes achieved precision, recall, and F1-score values of 1.0 on the held-out test load.

These results demonstrate strong cross-load separation on the current CWRU configuration. They must not be interpreted as evidence of equivalent performance on real factory data. CWRU is a controlled laboratory dataset with artificially introduced faults, and the current evaluation does not measure cross-machine, cross-sensor, or cross-dataset generalization.

## Project Structure

```text
signal-anomaly-detection/
│
├── data/
│   ├── metadata/
│   │   └── cwru_manifest.csv
│   └── raw/
│       └── cwru/
│
├── src/
│   ├── evaluation/
│   │   └── classification.py
│   │
│   ├── models/
│   │   ├── baselines.py
│   │   ├── model_dataset.py
│   │   └── persistence.py
│   │
│   ├── analysis/
│   │   └── feature_quality.py
│   │
│   ├── datasets/
│   │   ├── cwru_dataset.py
│   │   └── splitting.py
│   │
│   ├── features/
│   │   ├── feature_table.py
│   │   ├── frequency_domain.py
│   │   └── time_domain.py
│   │
│   ├── loaders/
│   │   └── cwru.py
│   │
│   ├── pipelines/
│   │   ├── cwru_feature_pipeline.py
│   │   └── cwru_model_pipeline.py
│   │
│   └── preprocessing/
│       ├── signal_quality.py
│       └── windowing.py
│
├── tests/
├── docs/
├── Engineering Journal/
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

Earlier AI4I exploration modules remain in the repository as learning records, but the CWRU workflow is now the primary project pipeline.

## Installation

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

## How to Run

Run the complete machine-learning pipeline:

```powershell
python -m src.pipelines.cwru_model_pipeline
```

This command trains the baseline models, evaluates the selected classifier, and writes the final model artifact to:

```text
artifacts/models/cwru_logistic_regression.joblib
```

Run the complete CWRU feature pipeline:

```powershell
python -m src.pipelines.cwru_feature_pipeline
```

Run all automated tests:

```powershell
python -m pytest -v
```

Run the Ruff code-quality check:

```powershell
python -m ruff check src tests
```

Check code formatting:

```powershell
python -m ruff format --check src tests
```

Automatically format the source code and tests:

```powershell
python -m ruff format src tests
```

## Current Test Coverage

The current test suite covers:

- MAT file loading.
- Missing RPM handling.
- Missing drive-end signal detection.
- Signal quality validation.
- Window construction.
- Short-signal rejection.
- Window metadata construction.
- Load-based splitting.
- Group leakage detection.
- Time-domain feature extraction.
- FFT power spectrum calculation.
- Frequency-domain feature extraction.
- Batch feature-table construction.
- Feature quality analysis.
- Model feature-schema validation.
- Train, validation, and test model preparation.
- Dummy classifier training.
- Logistic Regression scaling and training.
- Random Forest training.
- Classification metrics.
- Confusion-matrix construction.
- Per-class classification reports.
- Model artifact save-and-load round trips.

Current expected result:

```text
41 passed
```

## Data Limitations

- The bearing faults were artificially introduced in a laboratory environment.
- The current dataset represents one experimental test rig.
- Overlapping windows increase the number of samples but do not create independent experiments.
- The load-based split evaluates cross-load generalization but not cross-machine generalization.
- Normal recordings are longer than fault recordings, producing class imbalance.
- The current features are generic vibration features and do not yet include bearing-characteristic-frequency or envelope-analysis features.

## Development Roadmap

- [x] V0.2 – Initial data-analysis foundation
- [x] V0.5 – Leakage-aware CWRU window dataset
- [x] V0.8 – Time-domain and frequency-domain feature pipeline
- [x] V1.0 – Machine-learning baseline models
- [ ] V1.5 – Deep-learning baseline and detailed evaluation
- [ ] V2.0 – FastAPI online inference service
- [ ] V2.5 – Database, alerts, dashboard, Docker, and project documentation

## Technologies

- Python
- NumPy
- Pandas
- SciPy
- Pytest
- Ruff
- Git
- Scikit-learn
- Joblib
