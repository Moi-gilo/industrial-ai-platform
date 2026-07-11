# Day 2 - Pandas and Dataset Introduction

## Learning Objectives

* Install Pandas
* Understand DataFrame
* Understand Features and Labels
* Read a real industrial dataset

---

# 1. Installing Pandas

Command:

```powershell
pip install pandas
```

Purpose:

Install the Pandas library for data analysis and data processing.

Dependencies installed automatically:

* numpy
* python-dateutil
* tzdata
* six

---

# 2. Testing Pandas Installation

Enter Python:

```powershell
python
```

Import Pandas:

```python
import pandas as pd
```

Exit Python:

```python
exit()
```

If no error appears, Pandas has been installed successfully.

---

# 3. Checking the Pandas Version

Command:

```python
pd.__version__
```

Purpose:

Display the current Pandas version.

Example:

```python
print(pd.__version__)
```

---

# 4. DataFrame

Create a DataFrame:

```python
df = pd.DataFrame(data)
```

A DataFrame can be viewed as an Excel-style table.

Example:

| temperature | speed |
| ----------- | ----- |
| 300         | 1500  |
| 310         | 1600  |

---

# 5. Why Use DataFrames?

Benefits:

* Organize data efficiently
* Filter data easily
* Perform calculations quickly
* Prepare data for machine learning

---

# 6. Features and Labels

## Features

Input information used for prediction.

Examples:

* Temperature
* Speed
* Torque
* Tool Wear

## Label

The value we want to predict.

Example:

* Machine Failure

Workflow:

Features → Model → Label

Example:

Temperature + Speed + Torque + Wear → Predict Failure

---

# 7. Predictive Maintenance

Definition:

Predicting equipment failures before they occur.

Goal:

Prevent unexpected downtime and reduce maintenance costs.

Applications:

* Smart Manufacturing
* Industrial AI
* Smart Oil Fields
* Railway Maintenance

---

# 8. AI4I 2020 Dataset

Dataset:

AI4I 2020 Predictive Maintenance Dataset

Purpose:

Practice industrial equipment failure prediction.

Location:

```text
data/
└── ai4i2020.csv
```

---

# 9. Reading a CSV File

Code:

```python
import pandas as pd

df = pd.read_csv("data/ai4i2020.csv")

print(df)
```

Run:

```powershell
python src/load_data.py
```

Result:

```text
10000 rows × 14 columns
```

Meaning:

The dataset has been loaded successfully.

---

# 10. File Paths

Current directory:

```text
.
```

Parent directory:

```text
..
```

Examples:

```python
data/ai4i2020.csv
```

Access the data folder in the current directory.

```python
./data/ai4i2020.csv
```

Same meaning as above.

```python
../data/ai4i2020.csv
```

Move to the parent directory first, then enter the data folder.

---

# 11. Important Concepts Learned Today

## Pandas

A Python library for data analysis.

## DataFrame

An Excel-like table structure.

## Feature

Input information used by a model.

## Label

The output value the model tries to predict.

## Predictive Maintenance

Predicting failures before they happen in order to reduce downtime and financial loss.

---
