# Industrial Bearing Fault Diagnosis

An industrial AI project for vibration-based bearing fault diagnosis.

The project implements a leakage-aware ML/DL comparison pipeline and a validated online inference API for vibration-based bearing fault diagnosis using the Case Western Reserve University Bearing Data Center dataset.

## Project Status

Current milestone: **V2.0 – FastAPI Online Inference Service**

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
- Train a class-balanced deep MLP directly from raw 2048-sample signal windows.
- Compare engineered-feature ML and raw-signal DL under the same load-based protocol.
- Measure probability quality using log loss, macro ROC-AUC, multiclass Brier score, and expected calibration error.
- Analyze confidence, prediction margins, entropy, and individual errors.
- Interpret scaled Logistic Regression coefficients and first-layer MLP input weights.
- Write a reproducible detailed-evaluation report bundle.
- Load the selected model once during API startup and fail fast on an invalid artifact.
- Validate raw signal length, sampling rate, numeric values, and feature compatibility.
- Reuse the exact offline feature pipeline for single-window and bounded batch inference.
- Return ordered class probabilities with an explicit in-distribution confidence warning.
- Expose health, model-contract, prediction, and interactive OpenAPI endpoints.
- Verify that online predictions match the offline feature-and-model pipeline.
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
Versioned Joblib Model Artifacts and Evaluation Reports
```

V1.5 also branches directly from the aligned raw windows:

```text
Aligned 2048-Sample Windows
      ↓
Training-Fitted StandardScaler
      ↓
64 → 32 → 16 ReLU MLP
      ↓
Validation ML/DL Comparison
      ↓
Final Held-Out Test Evaluation
      ↓
Confidence, Calibration, Error, and Weight Analysis
```

V2.0 serves the selected feature-based model:

```text
Raw 2048-Sample JSON Window + 12 kHz Sampling Rate
      ↓
Pydantic Request Validation
      ↓
Saved Artifact Contract Validation
      ↓
The Same 12-Feature Extraction Pipeline Used Offline
      ↓
Scaled Logistic Regression Probability Prediction
      ↓
Class, Ordered Probabilities, Confidence, and Limitation Warning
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

## V1.5 ML/DL Comparison

V1.5 compares the selected engineered-feature model with a deep MLP that receives the raw 2048-sample windows. Both models use identical train, validation, and test load groups. Selection is based only on validation Macro-F1; the test comparison is run after the design is frozen and is not used for tuning.

Validation results:

| Model | Accuracy | Balanced accuracy | Macro-F1 | Log loss | Macro ROC-AUC | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression + 12 features | 1.0000 | 1.0000 | 1.0000 | 0.0113 | 1.0000 | 0.0112 |
| Raw-signal MLP | 0.7597 | 0.5783 | 0.5824 | 1.0228 | 0.7695 | 0.2990 |

Held-out 3 HP test results after retraining on train plus validation:

| Model | Accuracy | Balanced accuracy | Macro-F1 | Log loss | Macro ROC-AUC | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression + 12 features | 1.0000 | 1.0000 | 1.0000 | 0.0067 | 1.0000 | 0.0066 |
| Raw-signal MLP | 0.7715 | 0.6006 | 0.5914 | 0.9619 | 0.8034 | 0.1556 |

The raw MLP learned the normal class well but confused fault types, especially inner-race and outer-race faults with ball faults. This contrast is important: the perfect feature-model result depends strongly on the spectral and statistical representation and is not reproduced by an arbitrary high-capacity model trained on raw samples.

Logistic Regression remains the V2.0 deployment candidate because it has higher validation performance, much better probability calibration, and only 52 fitted coefficients and intercepts versus 133,812 MLP parameters.

See [docs/V1.5_Deep_Learning_Detailed_Evaluation.md](docs/V1.5_Deep_Learning_Detailed_Evaluation.md) for the full experiment design and interpretation.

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
│   ├── api/
│   │   ├── app.py
│   │   ├── schemas.py
│   │   └── service.py
│   │
│   ├── evaluation/
│   │   ├── classification.py
│   │   └── probability.py
│   │
│   ├── models/
│   │   ├── baselines.py
│   │   ├── deep_learning.py
│   │   ├── model_dataset.py
│   │   ├── persistence.py
│   │   └── raw_signal_dataset.py
│   │
│   ├── analysis/
│   │   ├── feature_quality.py
│   │   └── model_interpretation.py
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
│   │   ├── cwru_model_pipeline.py
│   │   └── cwru_v1_5_pipeline.py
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

Start the V2.0 inference API from the project root after generating the selected
model artifact:

```powershell
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Then open the interactive documentation at:

```text
http://127.0.0.1:8000/docs
```

The default trusted model artifact is:

```text
artifacts/models/cwru_logistic_regression.joblib
```

Set `CWRU_MODEL_ARTIFACT` before starting the server to use a different trusted
local artifact. Never load an artifact supplied by an API caller because Joblib
uses pickle-based deserialization.

V2.0 endpoints:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Confirm that the validated model is loaded and ready. |
| `GET` | `/model-info` | Inspect sampling rate, window size, features, classes, and limitations. |
| `POST` | `/predict` | Predict one validated raw vibration window. |
| `POST` | `/predict/batch` | Predict 1 to 32 independent windows in request order. |

See [docs/V2.0_FastAPI_Online_Inference.md](docs/V2.0_FastAPI_Online_Inference.md)
for the API contract, architecture, examples, and limitations.

Run the complete V1.5 ML/DL comparison and detailed evaluation:

```powershell
python -m src.pipelines.cwru_v1_5_pipeline
```

This writes two reproducible model artifacts:

```text
artifacts/models/cwru_logistic_regression.joblib
artifacts/models/cwru_raw_signal_mlp.joblib
```

Detailed CSV and JSON reports are generated under `outputs/reports/v1_5/`.

Run the earlier V1.0 machine-learning-only pipeline:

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
- Raw-signal split validation and alignment.
- Deep MLP training, probability output, and reproducibility.
- MLP parameter counting.
- Probability-input validation and detailed prediction tables.
- Multiclass probability, calibration, confidence, and error metrics.
- Logistic coefficient and MLP input-weight interpretation tables.
- Raw-signal model artifact save-and-load round trips.
- API startup and health reporting.
- Public model-contract reporting.
- Single-window and bounded batch inference.
- Sampling-rate, signal-length, finite-value, constant-signal, and schema rejection.
- Fail-fast behavior for a missing model artifact.
- Exact agreement between online and offline predictions and probabilities.

Current expected result:

```text
60 passed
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
- [x] V1.5 – Deep-learning baseline and detailed evaluation
- [x] V2.0 – FastAPI online inference service
- [ ] V2.5 – Database, alerts, dashboard, Docker, and project documentation

## Technologies

- Python
- NumPy
- Pandas
- SciPy
- FastAPI
- Pydantic
- Uvicorn
- HTTPX
- Pytest
- Ruff
- Git
- Scikit-learn
- Joblib
