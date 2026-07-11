# Day 4 - Data Analysis and Industrial AI Thinking

## 1. New Python Knowledge

### for Loop

```python
for feature in features:
```

Meaning:

- `for` → Start a loop.
- `feature` → Loop variable.
- `in` → Take one item from a list.
- `features` → The list to iterate through.
- `:` → The following indented code belongs to the loop.

The loop repeats the indented code for every item in the list.

---

### print("=" * 50)

```python
print("=" * 50)
```

Meaning:

- `"="` is a string.
- `* 50` repeats the string 50 times.
- Used only to make the output easier to read.

Example:

==================================================

---

### groupby()

```python
df.groupby("Machine failure")
```

Meaning:

Group the dataset according to the values in the "Machine failure" column.

Group 1:

Machine failure = 0

Group 2:

Machine failure = 1

---

### mean()

```python
.mean()
```

Calculate the average value of each group.

Example:

Average Tool Wear

Normal Machines

vs

Failed Machines

---

## 2. Industrial AI Concepts

### Feature

Input information used by the AI model.

Examples:

- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear

Usually represented as:

```python
X
```

---

### Label (Target)

The value the AI model tries to predict.

Example:

```text
Machine Failure
```

Usually represented as:

```python
y
```

---

### Why can't Machine Failure be inside X?

Because Machine Failure is the answer.

The model should predict it instead of seeing it during training.

This is called:

**Data Leakage**

Data Leakage can produce extremely high accuracy but has no practical value.

---

## 3. EDA (Exploratory Data Analysis)

EDA means:

Explore the dataset before building a machine learning model.

Questions to ask:

- How many failures?
- Which features are important?
- Are there missing values?
- Are there unusual values?
- Does each feature make engineering sense?

---

## 4. Correlation vs Causation

Correlation:

Two variables change together.

Example:

Higher Tool Wear

↓

Higher Failure Rate

---

Causation:

One variable directly causes another.

Example:

Poor lubrication

↓

Higher Temperature

↓

Bearing Failure

Correlation does NOT always mean causation.

---

## 5. Engineering Thinking

Never trust only the average.

Always investigate:

- Distribution
- Thresholds
- Engineering meaning
- Cost of sensors
- Business value

---

## 6. Business Case Discussion

### Why not use only one sensor?

Although Tool Wear performs well,

it cannot detect every failure mode.

Different failures may require different sensors.

Examples:

- Bearing Failure
- Lubrication Failure
- Overheating
- Shaft Misalignment

Using multiple useful features generally creates a more reliable model.

---

### Data Drift

A model trained on old data may perform poorly on new data.

Possible reasons:

- New machine versions
- Different operating environments
- Different production materials
- Different workloads

The world changes.

The model must evolve with it.

---

## 7. Debug Skills Learned

Common Errors:

ModuleNotFoundError

↓

Package not installed or virtual environment not activated.

---

FileNotFoundError

↓

Wrong file path.

---

KeyError

↓

Column name is incorrect.

Always check:

```python
print(df.columns)
```

before manually typing column names.

---

## 8. Key Takeaways

- Understand the difference between Feature and Label.
- Never put the answer into X.
- Correlation is not causation.
- Business value is more important than accuracy.
- Always validate assumptions using data.
- Models must adapt when data changes.
- Good AI engineers solve business problems, not just programming problems.

---

## 9. New Vocabulary

EDA — Exploratory Data Analysis

Feature — Input Variable

Label — Prediction Target

Correlation — 相关性

Causation — 因果关系

Data Leakage — 数据泄漏

Data Drift — 数据漂移

Feature Engineering — 特征工程

Business Value — 商业价值

Predictive Maintenance — 预测性维护

Generalization — 泛化能力

Debug — 调试