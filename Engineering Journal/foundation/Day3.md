Day 3 Notes – EDA and Business Understanding
1. What is EDA?

EDA stands for:

Exploratory Data Analysis

EDA is the process of understanding the dataset before building a machine learning model.

The goal is to:

Understand the data
Find patterns
Detect problems
Generate business hypotheses

Important idea:

EDA is not about code.

EDA is about understanding the data and finding useful patterns.
2. Viewing the Dataset

Code:

import pandas as pd

df = pd.read_csv("data/ai4i2020.csv")

print(df.head())

Purpose:

Display the first 5 rows of the dataset.

Useful for:

Checking column names
Understanding the structure
Getting a first impression of the data
3. Understanding Important Columns
UDI
Unique Data Identifier

Purpose:

Unique record ID.

Usually not useful for model training.

Product ID

Example:

M14860
L47181

Purpose:

Product identifier.
Type

Possible values:

L
M
H

Meaning:

L = Low
M = Medium
H = High

Represents product category rather than product ID.

Air Temperature [K]
Ambient air temperature.

Unit:

Kelvin (K)
Process Temperature [K]
Machine operating temperature.
Rotational Speed [rpm]
Machine rotational speed.

Unit:

rpm = Revolutions Per Minute

Example:

1500 rpm
=
1500 rotations per minute
Tool Wear [min]
Tool operating time.

Unit:

minutes

Interpretation:

Higher tool wear generally means higher wear and tear.
Machine Failure

Target variable:

0 = Normal

1 = Failure

This is the label we want to predict.

4. Checking Dataset Information

Code:

print(df.info())

Purpose:

View data types and missing values.

Results:

10000 rows
14 columns

Data types:

float64 = decimal numbers

int64 = integers

str = text
5. Missing Values

Observation:

Every column has:

10000 non-null

Conclusion:

No missing values.

This makes the dataset easier to work with.

6. Statistical Summary

Code:

print(df.describe())

Important terms:

count
Number of records.
mean
Average value.
std
Standard deviation.

Meaning:

How much the data varies.

Large std:

Large variation.

Small std:

Stable values.
min
Minimum value.
max
Maximum value.
25%
First quartile.

25% of values are below this number.

50%
Median.

Middle value of the dataset.

75%
Third quartile.

75% of values are below this number.

7. Engineering Hypotheses
Hypothesis 1
Higher Tool Wear
→ Higher Failure Risk

Reason:

Longer operating time usually means more wear.
Hypothesis 2
Higher Rotational Speed
→ Higher Failure Risk

Reason:

Higher speed may increase stress and wear.
8. Class Imbalance

Code:

print(df["Machine failure"].value_counts())

Result:

0    9661

1     339

Meaning:

Normal machines: 9661

Failed machines: 339

Percentages:

Normal:
96.61%

Failure:
3.39%

This is called:

Class Imbalance

Meaning:

One class has many more samples than the other.

Why it matters:

A model that always predicts:

0

would still achieve:

96.61% accuracy

but would never detect failures.

9. Business Thinking

Example:

Machine A

Wear = 20

Speed = 1500

Machine B

Wear = 250

Speed = 1500

Machine C

Wear = 250

Speed = 2800

Risk ranking:

C > B > A

Reason:

High wear + high speed
=
highest risk
10. Key Concepts Learned Today
EDA
Exploratory Data Analysis

Feature
Input variable

Label
Output variable

Machine Failure
Target variable

Class Imbalance
Uneven class distribution

Hypothesis
Business assumption to be tested

Standard Deviation
Measure of variation
Day 3 Key Takeaway
EDA is not about code.

EDA is about understanding the data and finding useful patterns.

中文：

EDA不是写代码。

EDA是在理解数据，并从数据中发现规律。