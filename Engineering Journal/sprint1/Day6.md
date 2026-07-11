# Sprint 1 - Day 6

## Python & Pandas

### 1. Basic Statistics

Learned three commonly used statistics functions.

```python
len(df)
```

Returns the number of rows.

```python
df.count()
```

Returns the number of non-null values for each column.

```python
df["Torque [Nm]"].mean()
```

Returns the average value.

---

### 2. Failure Analysis

Created a failure analysis workflow.

```python
failures = df[df["Machine failure"] == 1]
```

Calculated:

- Failure count
- Failure rate
- Average torque
- Average tool wear

---

### 3. Percentage Formatting

Learned two ways to display percentages.

```python
value * 100
```

or

```python
f"{value:.2%}"
```

---

### 4. Boolean Indexing (Deep Understanding)

Boolean indexing works in two steps.

Step 1

Generate a Boolean Series.

```python
condition = df["Torque [Nm]"] > 60
```

Step 2

Use the Boolean Series to filter the DataFrame.

```python
df[condition]
```

---

## Software Engineering

### 1. Read vs Write

Read operations

- mean()
- count()
- describe()
- corr()
- len()

do not modify the DataFrame.

Write operations

```python
df["column"] = ...
```

modify the DataFrame.

---

### 2. Report Design

Current stage:

Keep filtering, statistics and report generation in one function.

Future stage:

Split into:

- Data Filtering
- Statistics
- Report Generation

when project complexity increases.

---

### 3. API Thinking

The behavior of:

```python
df[...]
```

depends on the object type inside the brackets.

- str → select one column
- list → select multiple columns
- Boolean Series → filter rows

---

## Enterprise Thinking

Data analysis usually follows this workflow.

Business Question

↓

Filter Data

↓

Calculate Statistics

↓

Find Patterns

↓

Draw Conclusions

---

## Project Progress

Platform now supports:

- Data Quality Report
- Correlation Analysis
- Feature Filtering
- Failure Report
- Basic KPI Calculation
- Boolean Filtering
- Basic EDA Workflow

---

## Today's Biggest Gain

Today I no longer viewed Boolean Indexing as a syntax rule.

I understand that Pandas first creates a Boolean Series, then uses it as a filter to build a new DataFrame.