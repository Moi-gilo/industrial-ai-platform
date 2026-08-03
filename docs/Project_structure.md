# Project Structure

## Primary CWRU Workflow

The CWRU bearing workflow is the primary development path of the project.

Its current responsibility is to transform raw vibration recordings into a validated, leakage-aware, ML-ready feature dataset.

```text
Raw MAT Files
      ↓
Signal Loading
      ↓
Signal Quality Validation
      ↓
Window Construction
      ↓
Window Metadata
      ↓
Load-Based Splitting
      ↓
Feature Extraction
      ↓
Feature Quality Analysis
```

## Data Layer

### `data/raw/cwru/`

Stores the original CWRU MAT files.

The raw dataset is excluded from Git because it is external source data and can be downloaded separately.

### `data/metadata/cwru_manifest.csv`

Contains the manually verified mapping between each MAT file and its experimental metadata.

The fields include:

- File name
- Official experiment name
- Fault label
- Motor load
- Nominal RPM
- Sampling rate
- Fault size
- Outer-race fault position

The manifest separates dataset-specific knowledge from Python source code.

## Loader Layer

### `src/loaders/cwru.py`

Loads one CWRU MAT file.

Responsibilities:

- Validate the input path.
- Validate the MAT file extension.
- Locate the drive-end vibration signal.
- Extract the RPM value when available.
- Convert the vibration signal into a one-dimensional NumPy array.
- Allow missing RPM values for files that do not contain RPM metadata.

## Preprocessing Layer

### `src/preprocessing/signal_quality.py`

Checks the quality of a one-dimensional vibration signal.

The checks include:

- NumPy array type
- One-dimensional shape
- Non-empty signal
- Numeric data type
- Missing values
- Infinite values
- Constant signal

### `src/preprocessing/windowing.py`

Divides a long signal into fixed-length overlapping windows.

It returns:

- A two-dimensional window array
- The starting sample index of every window

The current project configuration uses:

```text
Window size: 2048 samples
Stride:      1024 samples
Overlap:     50%
```

## Dataset Layer

### `src/datasets/cwru_dataset.py`

Builds the complete window-level CWRU dataset.

Responsibilities:

- Read the CWRU manifest.
- Validate required manifest columns.
- Detect missing and duplicated file names.
- Load every MAT file.
- Run signal quality validation.
- Construct overlapping windows.
- Generate one metadata row for every window.
- Verify that window and metadata counts match.

### `src/datasets/splitting.py`

Assigns window metadata to training, validation, and test sets according to motor load.

Current mapping:

```text
0 HP and 1 HP → train
2 HP          → validation
3 HP          → test
```

The module also checks:

- Missing load mappings
- Required split names
- Label coverage in every split
- Source-group leakage between splits

## Feature Layer

### `src/features/time_domain.py`

Extracts eight time-domain features from one signal window:

- Mean
- Standard deviation
- Root mean square
- Peak-to-peak amplitude
- Absolute peak
- Skewness
- Pearson kurtosis
- Crest factor

The module rejects invalid, non-finite, empty, multidimensional, non-numeric, and constant windows.

### `src/features/frequency_domain.py`

Calculates a one-sided FFT power spectrum and extracts four frequency-domain features:

- Dominant frequency
- Spectral centroid
- Spectral bandwidth
- Normalized spectral entropy

Before calculating the FFT, the module:

- Converts the window to `float64`.
- Removes the signal mean.
- Applies a Hann window.
- Uses a real-valued FFT.
- Excludes the zero-frequency component during feature extraction.

### `src/features/feature_table.py`

Converts a two-dimensional window array into a feature table.

Each input window becomes one output row containing:

```text
window_id + 8 time-domain features + 4 frequency-domain features
```

The module verifies:

- Window array shape
- Metadata type
- Window and metadata counts
- Required metadata columns
- Missing sampling rates
- Missing window IDs
- Duplicate window IDs
- Feature-extraction failures

## Analysis Layer

### `src/analysis/feature_quality.py`

Validates and summarizes the extracted feature table.

The quality summary reports:

- Number of rows
- Number of numerical features
- Missing-value count
- Infinite-value count
- Constant-feature count
- Window-ID alignment

The module also calculates median feature values for each fault label.

Median values are used for the initial comparison because vibration features may contain large impulse-related outliers.

## Pipeline Layer

### `src/pipelines/cwru_feature_pipeline.py`

Coordinates the complete CWRU feature workflow.

The pipeline calls:

```text
build_cwru_window_dataset()
        ↓
assign_load_based_splits()
        ↓
build_feature_table()
        ↓
summarize_feature_quality()
        ↓
calculate_label_feature_medians()
```

The pipeline keeps the feature table and split metadata as separate aligned DataFrames.

This separation makes the future model inputs explicit:

```text
Feature table          → X
Metadata label column  → y
Metadata split column  → train/validation/test
```

Run the pipeline with:

```powershell
python -m src.pipelines.cwru_feature_pipeline
```

## Test Layer

### `tests/test_cwru_loader.py`

Tests:

- Signal and RPM loading
- Missing RPM handling
- Missing drive-end signal rejection

### `tests/test_signal_quality.py`

Tests:

- Clean signals
- Invalid values
- Constant signals

### `tests/test_windowing.py`

Tests:

- Expected window construction
- Short-signal rejection

### `tests/test_cwru_dataset.py`

Tests the construction and alignment of windows and metadata using temporary MAT files.

### `tests/test_splitting.py`

Tests:

- Load-to-split mapping
- Group-leakage rejection
- Missing load mapping

### `tests/test_time_domain.py`

Tests:

- Expected time-domain feature values
- Invalid input types and shapes
- Empty windows
- Non-numeric values
- Non-finite values
- Constant windows

### `tests/test_frequency_domain.py`

Tests:

- FFT frequency detection
- Constant-window rejection
- Invalid sampling rates
- Frequency-domain feature extraction

### `tests/test_feature_table.py`

Tests:

- One output row per window
- Window and metadata count validation
- Duplicate window-ID rejection

### `tests/test_feature_quality.py`

Tests:

- Feature quality summary
- Label-level median calculation
- Mismatched window-ID rejection

## Current Output

The current CWRU pipeline produces:

```text
Window array shape:  (3065, 2048)
Metadata shape:      (3065, 15)
Feature-table shape: (3065, 13)
Numerical features:  12
```

The expected automated test result is:

```text
29 passed
```

## Legacy AI4I Exploration

The following modules were developed during the earlier AI4I tabular-data exploration stage.

They remain in the repository as learning records but are not part of the primary CWRU pipeline.

### `src/load_data.py`

Loads the AI4I CSV dataset.

### `src/analysis/overview.py`

Generates a basic overview of a tabular dataset.

### `src/analysis/statistics.py`

Calculates descriptive and grouped statistics.

### `src/analysis/correlation.py`

Calculates feature correlations and selects highly correlated features.

### `src/preprocessing/filter.py`

Selects machine-failure records from the AI4I dataset.

### `src/preprocessing/quality.py`

Summarizes missing values, duplicated rows, and column data types.

### `src/preprocessing/summary.py`

Prints results from the earlier tabular analysis workflow.

### `src/visualization/charts.py`

Creates and saves basic charts.

### `main.py`

Runs the earlier AI4I analysis workflow.