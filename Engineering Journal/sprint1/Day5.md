# Sprint 1 - Day 5

## Python & Pandas

### 1. value_counts()

Learned how to count occurrences of categorical values.

```python
df["Type"].value_counts()
```

Returns a Series containing the count of each unique value.

---

### 2. Boolean Indexing

Boolean indexing filters rows using a Series of True/False values.

```python
df[df["Machine failure"] == 1]
```

True → Keep the row

False → Remove the row

---

### 3. Method Chaining

Methods can be chained because most Pandas methods return another object.

Example:

```python
df["Type"].value_counts().sort_index()
```

---

### 4. Data Type Inspection

Learned how to inspect return types.

```python
print(type(result))
```

or

```python
print(type(result).__name__)
```

---

### 5. VS Code IntelliSense

Configured:

- Python Extension
- Pylance
- Python Interpreter

Use:

```python
df.
```

to view available methods and attributes.

---

## Software Engineering

### 1. API Design

Learned that API design aims to reduce ambiguity.

Examples:

- df["column"] instead of df.column
- df.iloc[] instead of df[]
- loc vs iloc

---

### 2. Explicit is Better Than Implicit

Clear code is preferred over shorter code.

Readability is more important than saving a few keystrokes.

---

## Enterprise Thinking

- Methods belong to the object on the left side of "."
- Return values determine what can be done next.
- Use type() to verify unknown return types.
- Good API design minimizes ambiguity.

---

## Project Progress

Platform completed:

- Dataset Summary
- Missing Values
- Duplicate Values
- Data Types
- Dataset Description
- Correlation Analysis
- Basic Feature Analysis
- Boolean Filtering Foundation

---

## Today's Biggest Gain

Today I learned to think like an API designer instead of simply memorizing syntax.

I now understand that many Pandas design decisions are made to reduce ambiguity and improve code readability.