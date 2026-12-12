"""Calculate a user-based funnel from a deterministic event log."""
import pandas as pd

events = pd.DataFrame(
    [
        ("a", "visit"), ("a", "signup"), ("a", "purchase"),
        ("b", "visit"), ("b", "signup"),
        ("c", "visit"), ("c", "purchase"),
        ("d", "visit"),
    ],
    columns=["user", "event"],
)
steps = ["visit", "signup", "purchase"]
users_by_step = {
    step: set(events.loc[events["event"].eq(step), "user"]) for step in steps
}
counts = [len(users_by_step[step]) for step in steps]
print("step users:", dict(zip(steps, counts)))
for previous, current, n_previous in zip(steps[:-1], steps[1:], counts[:-1]):
    eligible = users_by_step[previous]
    reached_next = eligible & users_by_step[current]
    rate = len(reached_next) / len(eligible) if eligible else float("nan")
    print(f"{previous} -> {current}: {len(reached_next)}/{n_previous} = {rate:.2f}")
