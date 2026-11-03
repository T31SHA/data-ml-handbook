import numpy as np
rng = np.random.default_rng(3)
# daily error rate of a model: 5% for 60 days, then 5.5% after a silent upstream change
n = 2000                                            # labelled predictions per day
rate = np.r_[np.full(60, 0.050), np.full(40, 0.055)]
err = rng.binomial(n, rate) / n
mu0, sd = err[:30].mean(), err[:30].std(ddof=1)     # baseline from the first 30 days
k, h = 0.5, 5.0                                     # slack and threshold, in baseline sds
s, alarm = 0.0, None
for t, x in enumerate(err):
    s = max(0.0, s + (x - mu0) / sd - k)            # one-sided upper CUSUM
    if s > h and alarm is None: alarm = t
naive = [t for t, x in enumerate(err) if x > mu0 + 3 * sd]
print(f"baseline error {mu0:.4f}  sd {sd:.4f}   true change at day 60")
print(f"CUSUM (k=0.5, h=5) alarm at day {alarm}")
print(f"3-sigma single-day rule alarms on days {naive}")
# SLO burn rate: 99.5% of requests under 300 ms, measured over the last hour
slo, bad_frac = 0.995, 0.03
burn = bad_frac / (1 - slo)
print(f"burn rate {burn:.1f}x  -> 30-day error budget gone in {30 / burn:.1f} days")
