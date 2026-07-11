# Sprint 1 - Day 3

## Data Analysis

### 1. DataFrame.describe()

Learned how to generate a statistical summary for numeric columns.

Statistics include:

- count
- mean
- std
- min
- 25%
- 50%
- 75%
- max

---

### 2. Numeric vs Categorical Data

Numeric columns support:

- mean
- std
- min
- max

Categorical columns use different statistics such as:

- count
- unique
- top
- frequency

Learned why `Product ID` and `Type` are not included in `describe()` by default.

---

### 3. Standard Deviation (std)

Standard deviation measures how much data varies around the mean.

A larger standard deviation usually indicates greater variation.

Features with higher variation often provide more useful information for machine learning.

---

## Software Engineering

### 1. Report System Refactoring

Created reusable helper functions:

```python
generate_report(data)
format_section(title, content)
```

Responsibilities:

- `generate_report()` generates report content.
- `format_section()` formats the report layout.

---

### 2. Code Reuse

Applied the DRY principle by removing duplicated report-generation code.

One reusable function is now shared by multiple report modules.

---

### 3. API Simplification

Optimized:

```python
generate_report(title, data)
```

to

```python
generate_report(data)
```

because the title belongs to `format_section()`.

This makes the function interface cleaner and easier to maintain.

---

## Enterprise Thinking

Started thinking beyond writing Python code.

Questions considered today:

- Can this function be reused?
- Is this responsibility assigned to the correct function?
- Will this design still work when the platform grows?
- Should this feature belong to the report generator or the formatter?

---

## Project Progress

Completed:

- Dataset Summary
- Missing Value Report
- Duplicate Check
- Data Type Report
- Dataset Description
- Report Generation System

---

## Today's Biggest Gain

Today I realized that building an AI platform is not only about machine learning.

It is also about designing reusable, maintainable, and scalable software.

---

## Next Step

Sprint 1 - Day 4

Start Data Understanding:

- Correlation Analysis
- Data Distribution
- Outlier Detection
- Data Visualization