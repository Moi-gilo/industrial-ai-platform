# Sprint 1 - Day 4

## Python

### 1. Correlation Matrix

Learned how to calculate correlations between numeric features.

```python
df.corr(numeric_only=True)
```

A correlation matrix shows the relationship between every pair of numeric features.

---

### 2. DataFrame vs Series

A DataFrame is a two-dimensional table.

A Series is a one-dimensional column.

```python
df["Torque [Nm]"]      # Series
df[["Torque [Nm]"]]    # DataFrame
```

---

### 3. loc vs iloc

```python
df.loc[]
```

Select data using labels (names).

```python
df.iloc[]
```

Select data using integer positions.

---

### 4. Python Slice

```python
[start:end]
```

Python slicing is **left inclusive, right exclusive**.

Examples:

```python
a[2:5]
```

Returns index **2, 3, 4**.

```python
a[:5]
```

Returns index **0, 1, 2, 3, 4**.

---

### 5. Indexing

Without `:`

```python
a[2]
```

Select one element.

With `:`

```python
a[2:5]
```

Select a range of elements.

---

## Software Engineering

### 1. Function vs Method

Function

```python
print(df)
type(df)
len(df)
```

Method

```python
df.describe()
df.corr()
df.head()
```

A method belongs to an object.

A function belongs to Python itself.

---

### 2. Object-Oriented Thinking

Everything in Python is an object.

Examples:

- DataFrame
- Series
- list
- str

Objects have both:

- Data
- Methods

---

## Enterprise Thinking

- Understand why an API is designed before memorizing it.
- Learn the relationship between objects instead of isolated syntax.
- DataFrame contains multiple Series.
- Most AI libraries are object-oriented.

---

## Project Progress

Platform modules completed:

- Dataset Summary
- Missing Values
- Duplicate Values
- Data Types
- Dataset Description
- Correlation Analysis (Basic)

---

## Today's Biggest Gain

Today I understood the relationship between:

DataFrame

↓

Series

↓

Methods

↓

Python Objects

Instead of memorizing Pandas syntax, I now understand how the library is designed.

---

## Next Step

Sprint 1 - Day 5

Start Feature Analysis.

Learn:

- value_counts()
- Category Distribution
- Class Imbalance
- Feature Importance


## Enterprise Notes

- Think in objects, not variables.
- A DataFrame is a collection of Series.
- Use Methods because behaviors belong to objects.
- Learn the design before learning the syntax.
- Python slicing always follows: left inclusive, right exclusive.