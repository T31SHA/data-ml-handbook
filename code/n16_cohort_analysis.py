"""Compute age-based retention from a small deterministic event table."""
import pandas as pd

events = pd.DataFrame(
    [
        ("u1", "2025-01", "2025-01"),
        ("u1", "2025-01", "2025-02"),
        ("u1", "2025-01", "2025-03"),
        ("u2", "2025-01", "2025-01"),
        ("u2", "2025-01", "2025-02"),
        ("u3", "2025-02", "2025-02"),
        ("u3", "2025-02", "2025-03"),
        ("u4", "2025-02", "2025-02"),
    ],
    columns=["user", "cohort", "active_month"],
).drop_duplicates()
events["age"] = (
    pd.PeriodIndex(events["active_month"], freq="M")
    - pd.PeriodIndex(events["cohort"], freq="M")
).map(lambda delta: delta.n)

retention = events.groupby(["cohort", "age"])["user"].nunique().unstack()
cohort_size = events.groupby("cohort")["user"].nunique()
retention = retention.div(cohort_size, axis=0)
print("cohort sizes:", cohort_size.to_dict())
print("retention by age:")
print(retention.round(2).to_string())
