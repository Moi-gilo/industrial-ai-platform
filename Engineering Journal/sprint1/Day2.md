# Sprint 1 - Day 2

## Python

### 1. for Loop
- Iterate through data one item at a time.
- Commonly used for rows, columns, files and models.

```python
for column, value in data.items():
```

### 2. .items()
- Iterate through a pandas Series or dictionary.
- Returns `(key, value)`.

```python
for column, value in data.items():
```

### 3. +=
- Append new content to an existing string.

```python
report += line
```

### 4. f-string Alignment

```python
f"{column:<25}{value}"
```

- `<25` means left alignment with a width of 25 characters.
- Used to generate clean enterprise reports.

---

## Software Engineering

### 1. Helper Functions

Created reusable helper functions.

```python
generate_report()
format_section()
```

### 2. DRY Principle

**Don't Repeat Yourself**

Extract reusable code instead of writing duplicate logic.

### 3. Single Responsibility Principle (SRP)

Each function should have only one responsibility.

```text
generate_report()
```

Generate report content only.

```text
format_section()
```

Format the report layout only.

### 4. API Design

Keep function interfaces as simple as possible.

Optimized from:

```python
generate_report(title, data)
```

to:

```python
generate_report(data)
```

because `title` belongs to `format_section()`.

### 5. Code Review

Review focuses on:

- Readability
- Consistency
- Maintainability
- Reusability
- Responsibility Separation

---

## Enterprise Principles

- Write once, use many times.
- Keep interfaces as small as possible.
- One function, one responsibility.
- Design for future maintenance.
- Consistent naming improves readability.

---

## Project Progress

Completed **Data Quality Module V0.1**

Finished modules:

- dataset_summary()
- check_missing()
- check_duplicate()
- check_dtype()
- generate_report()
- format_section()

---

## Today's Biggest Gain

Today I started thinking like a software engineer instead of only writing Python.

I learned to ask:

- Which function should own this responsibility?
- Should this logic be reused?
- Is this interface simple enough?
- Will this design still work when the platform grows?

---

## Next Step

Sprint 1 - Day 3

Start **Exploratory Data Analysis (EDA)**

Learn to understand data before building AI models.

## Enterprise Notes

- Python is only a tool; software design is more important.
- Good code is easy to extend and maintain.
- Think about responsibilities before writing code.
- Always ask: "If the requirement changes tomorrow, which function should I modify?"