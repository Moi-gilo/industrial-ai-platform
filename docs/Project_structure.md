# Project Structure

## Current CWRU Pipeline

### data/

- `raw/cwru/`: Stores the original CWRU MAT files. This directory is excluded from Git.
- `metadata/cwru_manifest.csv`: Maps each MAT file to its label, load, sampling rate, fault size, and other experiment metadata.

### src/loaders/

- `cwru.py`: Loads one CWRU MAT file and extracts the drive-end vibration signal and RPM value.

### src/preprocessing/

- `signal_quality.py`: Checks whether a vibration signal contains NaN values, infinite values, non-numeric values, or constant values.
- `windowing.py`: Divides a long one-dimensional vibration signal into fixed-length overlapping windows and records their starting positions.

### src/datasets/

- `cwru_dataset.py`: Reads the manifest, loads each signal, validates its quality, creates windows, and produces the corresponding window metadata.
- `splitting.py`: Assigns windows to training, validation, and test sets according to motor load, while checking label coverage and group leakage.

### tests/

- `test_cwru_loader.py`: Tests MAT file loading, missing RPM handling, and missing drive-end signal errors.
- `test_signal_quality.py`: Tests valid signals, invalid values, and constant-signal detection.
- `test_windowing.py`: Tests window construction and short-signal rejection.
- `test_cwru_dataset.py`: Tests the complete CWRU window dataset construction process.
- `test_splitting.py`: Tests load-based splitting, unmapped loads, and data leakage detection.

## Legacy AI4I Exploration

These modules were created during the earlier AI4I data-analysis stage and are not part of the current CWRU pipeline.

### src/analysis/

- `overview.py`: Generates a basic overview of a tabular dataset.
- `statistics.py`: Calculates descriptive and grouped statistics.
- `correlation.py`: Calculates correlations and selects highly correlated features.

### src/preprocessing/

- `filter.py`: Selects machine-failure records from the AI4I dataset.
- `quality.py`: Summarizes missing values, duplicated rows, and column data types.
- `summary.py`: Prints the tabular data-analysis results.

### src/visualization/

- `charts.py`: Creates and saves bar charts.

### Other Files

- `src/load_data.py`: Loads the AI4I CSV dataset.
- `main.py`: Runs the earlier AI4I analysis workflow.
- `requirements.txt`: Lists the runtime dependencies.
- `requirements-dev.txt`: Lists the testing and code-quality dependencies.
- `README.md`: Describes the project, usage instructions, progress, and limitations.
