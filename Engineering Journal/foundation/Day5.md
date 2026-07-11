# Day 5 - Data Cleaning and Industrial Decision Making

## 1. Data Cleaning

Data Cleaning is the first step before building a machine learning model.

Workflow:

Raw Data

↓

Data Cleaning

↓

EDA

↓

Feature Engineering

↓

Model Training

---

## 2. Missing Values

A missing value means some data is unavailable.

Example:

Temperature

300

301

NULL

299

Possible solutions:

- Delete the records
- Fill with the mean value
- Collect the data again
- Investigate the root cause first

---

## 3. Engineering Principle

Never ask:

"How do I fill missing values?"

Ask:

"Why are the values missing?"

Questions to consider:

- Sensor failure?
- Network interruption?
- PLC maintenance?
- Human operation?
- Data transmission error?

Root cause analysis is always more important than filling the data.

---

## 4. Root Cause Analysis

Good engineers do not make conclusions immediately.

Instead, they list possible causes.

Example:

Possible Causes:

- Sensor Failure
- Network Failure
- PLC Upgrade
- Scheduled Maintenance

Next Steps:

- Check sensor logs
- Check maintenance records
- Check PLC logs
- Check network status

Evidence is more important than assumptions.

---

## 5. Threshold

Machine learning models usually output probabilities.

Example:

0.82

This does NOT mean the machine will definitely fail.

The company decides the alarm threshold.

Examples:

0.70 → Alarm

0.90 → Alarm

0.98 → Alarm

Different industries require different thresholds.

---

## 6. Risk Assessment

Different industries accept different levels of risk.

Example:

Nuclear Power Plant

- False Negatives are unacceptable.
- Lower threshold is preferred.

Milk Tea Sealing Machine

- False Positives are acceptable.
- Higher threshold may reduce unnecessary stops.

Engineering decisions depend on business risk.

---

## 7. Cost Matrix

Machine learning should minimize business loss rather than maximize accuracy.

Example:

False Negative

↓

Huge financial loss

False Positive

↓

Inspection cost

The best model is the one with the lowest total business cost.

---

## 8. Data Drift

Old models may fail because the real world changes.

Possible reasons:

- New machine versions
- Different workloads
- Different materials
- Different environments

Models should be retrained regularly.

---

## 9. Engineering Thinking

Always ask:

1. Why did this happen?
2. What evidence supports my conclusion?
3. What should I check next?
4. How can the system be improved?

Never jump to conclusions without evidence.

---

## 10. Debug Skills

When data looks abnormal:

Do NOT immediately modify it.

Instead:

- Check logs
- Check sensors
- Check network
- Check maintenance records
- Verify the source of the data

---

## 11. Key Takeaways

- Data quality is more important than model complexity.
- Investigate before cleaning.
- Threshold depends on business risk.
- High accuracy does not always mean high value.
- Industrial AI is about solving engineering problems, not only writing code.
- Root Cause Analysis is an essential engineering skill.

---

## 12. New Vocabulary

Data Cleaning

Missing Value

Threshold

Root Cause Analysis

Evidence

Risk Assessment

Cost Matrix

Data Drift

Business Cost

Industrial Incident

Sensor Failure

Network Failure

PLC