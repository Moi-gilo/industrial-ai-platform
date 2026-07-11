# Sprint 1 - Day 8

## Software Engineering

### 1. Main Function

main() is the entry point of a program.

Its responsibility is to organize the workflow instead of doing the work itself.

Example:

Read Data

↓

EDA

↓

Statistics

↓

Visualization

↓

AI

↓

Report

---

### 2. __name__ == "__main__"

Purpose:

Run the program only when this file is executed directly.

If the file is imported as a module,

the code inside

if __name__ == "__main__":

will NOT execute.

This makes every module independently testable.

---

### 3. Data Flow

Every module has

Input

↓

Process

↓

Output

Modules communicate through outputs instead of sharing internal implementation.

---

### 4. Interface

A module should expose only its interface.

Example:

statistics = calculate_statistics(df)

Other modules only use:

statistics["mean"]

They should not care how mean is calculated.

---

### 5. Dependency

Modules depend only on the previous stage.

Correct:

Read Data

↓

Statistics

↓

Report

Avoid circular dependency.

---

### 6. Coupling

Low Coupling:

Modules know as little as possible about each other.

Each module only uses another module's interface.

---

### 7. Single Responsibility Principle

Each module should have one responsibility.

Example:

statistics.py

↓

Only calculate statistics.

Report generation belongs to report.py.

---

### 8. Naming

Code should explain itself.

Prefer:

calculate_failure_rate()

Instead of:

test()

Meaningful names reduce the need for comments.

---

### 9. DRY Principle

Don't Repeat Yourself.

Shared logic should be placed in one function.

Future modifications should happen in one place whenever possible.

---

### 10. Extension Point

A good platform leaves room for future expansion.

Example:

models/

├── random_forest.py

↓

Later

models/

├── random_forest.py

├── xgboost.py

├── transformer.py

No existing module needs to be rewritten.
