# Sprint 1 - Day 1 (2026-06-30)

## Goals
- Build the first Data Quality module.
- Learn enterprise-level Python function design.

## Completed
- ✅ dataset_summary(df)
- ✅ check_missing(df)
- ✅ format_section(title, content)

## New Python
- `len(df)`：Get row count.
- `len(df.columns)`：Get column count.
- `return`：Return data to the caller.
- `print()`：Display data.
- `f-string`：Insert variables into strings.
- `\n`：New line.
- `if __name__ == "__main__":`：Program entry for testing.
- `df.columns`：DataFrame attribute.
- `df.isnull().sum()`：Count missing values.

## Enterprise Principles
1. **Store once, reuse everywhere.**
2. **return ≠ print.**
3. **Separate business logic from testing.**
4. **DRY (Don't Repeat Yourself).**
5. **Helper Function**：Extract duplicated logic into reusable functions.

## Enterprise Improvements
- Added `format_section()` to unify report format.
- Standardized report output.
- Began separating reusable logic from business functions.

## Code Review
### Good
- Proper function design.
- Correct use of `return`.
- Better variable naming.
- Started using helper functions.

### Need Improvement
- Don't use Python built-in names (`sum`, `list`, `dict`) as variables.
- Keep report output format consistent.
- Don't rely on Pandas default display.

## New Technical Terms
- Helper Function
- Business Logic
- DRY
- Reusable Code
- Method Chaining

## Today's Reflection
Today I learned that writing code is not only about making it run. Good software should also be reusable, maintainable and easy to extend.

## Tomorrow
- Learn `for` loop.
- Build `check_duplicate(df)`.
- Build `check_dtype(df)`.
- Generate enterprise-style reports instead of using Pandas default output.