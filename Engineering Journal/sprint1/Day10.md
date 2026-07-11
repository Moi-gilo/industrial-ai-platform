# Sprint 1 - Day 10

## Today's Goal

Today I moved from architecture planning to real platform development.

I improved the existing modules, created the first working `main.py`, and connected the data processing and analysis functions into one complete workflow.

---

## What I Learned

### 1. Python Packages and Module Execution

I learned the difference between running a Python file and running a Python module.

File execution:

```bash
python src\analysis\statistics.py
```

Module execution:

```bash
python -m src.analysis.statistics
```

The `-m` option tells Python to run the file as part of the project package.

I also added `__init__.py` files so Python can recognize folders such as `src`, `analysis`, and `preprocessing` as packages.

---

### 2. Reusable Group Statistics

I changed the original machine-type comparison function into a reusable function:

```python
calculate_group_statistics(
    df,
    group_column,
    columns,
    method
)
```

The function can now:

- Group by different columns.
- Analyze different numerical columns.
- Use different statistical methods.
- Work with different DataFrames.

Example:

```python
result = calculate_group_statistics(
    failure_df,
    "Type",
    ["Torque [Nm]", "Tool wear [min]"],
    "mean"
)
```

---

### 3. Dynamic Method Calling

I learned how to use `getattr()` to call a method dynamically.

Example:

```python
group = df.groupby(group_column)[columns]

result = getattr(group, method)()
```

If:

```python
method = "mean"
```

Python runs:

```python
group.mean()
```

If:

```python
method = "max"
```

Python runs:

```python
group.max()
```

This avoids long `if` and `elif` blocks.

---

### 4. Correlation Analysis Module

I improved `correlation.py` and separated the correlation workflow into reusable functions.

The module can now:

- Calculate the full correlation matrix.
- Get correlations for one target column.
- Sort correlations.
- Remove invalid or unwanted columns.
- Select the top related features.

The main workflow is:

```text
Calculate Correlation
        ↓
Select Target Column
        ↓
Sort Results
        ↓
Remove Excluded Columns
        ↓
Select Top N Features
```

---

### 5. Data Leakage

I learned that some highly correlated columns cannot be used as model features.

For example:

```text
TWF
HDF
PWF
OSF
RNF
```

These columns already contain failure information.

Using them to predict `Machine failure` would give the model part of the answer.

This is called:

```text
Data Leakage
```

Therefore, these columns must be excluded before feature selection.

---

### 6. Full Data and Failure Data

I learned that different tasks require different datasets.

The full dataset is required for correlation with `Machine failure` because it contains both:

```text
Machine failure = 0
Machine failure = 1
```

The filtered failure dataset contains only:

```text
Machine failure = 1
```

Therefore, it is useful for studying failed machines, but it cannot be used to calculate correlation with `Machine failure`.

---

### 7. First Version of main.py

I created the first version of `main.py`.

It now connects several modules:

```text
Read CSV
    ↓
Filter Failure Data
    ↓
Check Missing Values
    ↓
Check Duplicate Rows
    ↓
Calculate Statistics
    ↓
Select Related Features
    ↓
Display Results
```

The `main.py` file only organizes the workflow.

The real work is still completed by the individual modules.

---

## Current Project Structure

```text
signal-anomaly-detection/
│
├── main.py
│
├── src/
│   ├── __init__.py
│   │
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── statistics.py
│   │   └── correlation.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── filter.py
│   │   ├── quality.py
│   │   └── summary.py
│   │
│   └── load_data.py
│
├── data/
├── models/
├── notebooks/
├── reports/
└── README.md
```

---

## Problems I Solved

### Function Object Error

Incorrect:

```python
failure_df = machine_failure_data
```

This stores the function itself.

Correct:

```python
failure_df = machine_failure_data(df)
```

This calls the function and returns a DataFrame.

---

### Multiple Column Selection

Incorrect:

```python
("Torque [Nm]", "Tool wear [min]")
```

Correct:

```python
["Torque [Nm]", "Tool wear [min]"]
```

Pandas requires a list when selecting multiple columns.

---

### Import Path Error

Incorrect:

```bash
python src.analysis.correlation
```

Correct:

```bash
python -m src.analysis.correlation
```

---

### Constant Target Problem

Using only failure data caused correlation results to become `NaN`.

Reason:

```text
Machine failure = 1
```

for every row.

A constant column has no variation, so correlation cannot be calculated.

---

## My Reflection

Today I started to connect separate functions into a real project workflow.

I also learned that reusable code should not depend on one fixed dataset, one fixed column, or one fixed statistical method.

The most important improvement was separating:

- Full dataset analysis.
- Failure-only analysis.
- Statistical analysis.
- Correlation-based feature selection.
- Main workflow control.

---

## Current Progress

Completed:

- Python package structure
- Module execution with `-m`
- Reusable grouped statistics
- Dynamic aggregation methods
- Correlation analysis workflow
- Basic feature selection
- Data leakage exclusion
- First working `main.py`
- First complete analysis pipeline

Next step:

- Improve the output structure.
- Move repeated configuration into one place.
- Continue developing the V0.1 platform.