# ML Monitoring and Reliability

tagline: Detecting data drift, concept drift and silent failures, and responding with alerts, rollbacks and retraining.

## What can go wrong

| Failure | Signal | Detect with |
|---|---|---|
| Pipeline break (nulls, schema change) | sudden jump in null rate, cardinality | data contracts, schema checks |
| Covariate drift $P(X)$ changes | input distributions shift | PSI, KS, embedding distance |
| Prior shift $P(Y)$ changes | prediction mean moves | label-free: prediction distribution |
| Concept drift $P(Y\mid X)$ changes | accuracy falls with stable inputs | delayed labels, proxy metrics |
| Training/serving skew | offline good, online bad | log features at serving and compare |

## Data contracts and input checks

Most production incidents are not drift in the statistical sense but broken plumbing: a renamed column, a unit change, a join that silently drops rows. These are cheap to catch before any model sees the data, so check them first and block the pipeline when they fail.

| Check | Example rule | Typical cause when it fires |
|---|---|---|
| Schema | column set and types equal the contract | upstream rename, type widening |
| Volume | row count within $\pm 3$ sd of the trailing 28-day mean for that weekday | partial load, duplicated batch |
| Freshness | max event time no older than 2 h | stalled job, clock or timezone bug |
| Null rate | per-column null share below a fixed ceiling | new optional field, failed join |
| Range and domain | values inside physical limits, categories in a known set | unit change (km vs m), new category |
| Uniqueness | primary key unique per partition | replayed messages, missing dedup |

Treat the contract as code: version it next to the producer, review changes, and fail loudly. A quality-check implementation appears in the Data Engineering Foundations chapter.

## Drift statistics

Population Stability Index over $B$ bins with reference shares $a_b$ and current shares $c_b$:

$$\text{PSI}=\sum_{b=1}^{B}(c_b-a_b)\ln\frac{c_b}{a_b}.$$

Common thresholds: below 0.1 stable, 0.1-0.25 moderate, above 0.25 large.

![](figures/v2_drift.svg)

@@code code/n10_drift.py@@
@@out code/out/n10_drift.txt@@

!!! pitfall "Pitfall: p-values on large samples"
    With thousands of rows, KS flags trivially small shifts as significant, as the 0.25 sd row shows. Alert on effect sizes (PSI, KS statistic) with thresholds tied to model impact, not on p-values.


### Many features, one alert

With $m$ features each tested at level $\alpha$, a stable system still raises about $m\alpha$ false alarms per check: 200 features at $\alpha=0.01$ give two a day. Rank features by importance to the model and alert on the top few individually; summarise the rest with a single statistic such as the share of features above a PSI threshold, or the AUC of a domain classifier trained to separate reference from current rows. An AUC near 0.5 means the two windows are indistinguishable; the features it relies on most explain the shift.

## Performance monitoring with delayed labels

When labels arrive late, track proxies (click-through, complaint rate), prediction-distribution stability and calibration on the subset already labelled.

Under pure covariate shift, $P(Y\mid X)$ is unchanged, so any metric can be re-estimated on labelled reference data by reweighting each row by how much more likely it is under the current inputs. Train a domain classifier to separate reference rows (label 0) from current rows (label 1); by Bayes' rule

$$w(x)=\frac{p_{\text{cur}}(x)}{p_{\text{ref}}(x)}=\frac{P(\text{cur}\mid x)}{P(\text{ref}\mid x)}\cdot\frac{n_{\text{ref}}}{n_{\text{cur}}},\qquad \widehat{\text{acc}}_{\text{cur}}=\frac{\sum_i w(x_i)\,\mathbb{1}[\hat y_i=y_i]}{\sum_i w(x_i)},$$

where the sum runs over labelled reference rows. The effective sample size

$$\text{ESS}=\frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}$$

says how many reference rows the estimate is really worth. When ESS is a small fraction of $n$, the current inputs lie where reference data is sparse and the estimate should not be trusted.

@@code code/n12_shift_estimate.py@@
@@out code/out/n12_shift_estimate.txt@@

The unweighted reference accuracy (0.750) overstates current performance; the reweighted estimate recovers most of the gap without a single current label. Clipping the largest weights raises ESS but pulls the estimate back toward the reference value, the usual bias-variance trade.

!!! pitfall "Pitfall: reweighting cannot see concept drift"
    Importance weighting assumes $P(Y\mid X)$ is fixed. If the relationship itself changes (fraud patterns adapt, a policy changes), the estimate stays optimistic. Keep a small, continuously labelled sample, even a few hundred rows a week, as the ground truth that every proxy is checked against.

### Calibration in production

For probability outputs, monitor calibration on the labelled subset as well as ranking metrics. With $B$ bins of predicted probability,

$$\text{ECE}=\sum_{b=1}^{B}\frac{n_b}{n}\left|\bar y_b-\bar p_b\right|,$$

where $\bar p_b$ is the mean prediction and $\bar y_b$ the observed positive rate in bin $b$. AUC can stay flat while calibration degrades, for example after a change in base rate; downstream decisions that use thresholds or expected values break first.

## Detecting change in a metric stream

A single-day threshold such as "alert if today's error exceeds the baseline by three standard deviations" reacts to large jumps but misses small persistent shifts. The cumulative sum (CUSUM) chart accumulates evidence over time. With standardised observations $z_t=(x_t-\mu_0)/\sigma$,

$$S_0=0,\qquad S_t=\max\left(0,\;S_{t-1}+z_t-k\right),\qquad \text{alarm when } S_t>h.$$

The slack $k$ is set to half the shift worth detecting (in standard deviations), and $h$ trades false alarms against delay. With $k=0.5$ and $h=5$ the average run length is about 465 observations with no change, and about 10 after a one-standard-deviation shift.

@@code code/n13_cusum.py@@
@@out code/out/n13_cusum.txt@@

The error rate rises from 5.0% to 5.5%, under one baseline standard deviation. The single-day rule never fires; CUSUM raises an alarm about two weeks after the change. Estimate $\mu_0$ and $\sigma$ from a clean window, restart $S_t$ after each investigated alarm, and run a mirrored lower chart when decreases matter too.

## Operating the system

- **Service level objectives** for latency, availability and freshness of features.
- **Shadow and canary deployments** before full rollout; automated rollback on guardrail breach.
- **Retraining policy**: scheduled, triggered by drift, or both. Every retrained model passes the same evaluation gate as the first.
- **Runbooks** for each alert: what it means, the first three things to check, and who owns it.

### Alerting on error budgets

An SLO of 99.5% over 30 days allows 0.5% bad events: the error budget. The burn rate is the observed bad fraction relative to that allowance,

$$\text{burn rate}=\frac{\text{bad fraction in window}}{1-\text{SLO}},$$

so a burn rate of 1 spends the budget exactly over the SLO period and a burn rate of $r$ spends it in $1/r$ of the period. Page on fast burns and open a ticket for slow ones. A common pairing for a 30-day SLO pages when the 1-hour burn rate exceeds 14.4 (2% of the budget in one hour) and opens a ticket when the 6-hour burn rate exceeds 6 (5% of the budget in six hours). Require a short window to agree as well, so the alert clears soon after recovery.

### Training/serving skew

Skew means the model sees different features online than it was trained on. The usual causes are two code paths for the same feature (SQL offline, application code online), point-in-time errors in the training set, stale online features and different defaults for missing values. Log the exact feature vector at serving time with the request id, join it later to the offline recomputation for the same entity and timestamp, and alert on the mismatch rate per feature. A shared feature definition for training and serving removes most of the problem at the source.

### Responding to an alert

1. Confirm the signal: is it the data, the monitor, or the model? Check pipeline health and contract failures before drift.
2. Bound the impact: affected segments, traffic share, and the business metric, not only the model metric.
3. Mitigate: roll back to the last good model, fall back to a rule or default, or pause the consumer. Restoring service comes before diagnosis.
4. Diagnose and fix the cause, then retrain only if the data that the fix produces is trustworthy.
5. Write it up: timeline, detection delay, and the check that would have caught it earlier. Add that check.

!!! rule "Rule of thumb"
    Monitor inputs, outputs and outcomes. Inputs warn earliest, outcomes matter most.

## Cheat card: Monitoring

- Data contracts catch breaks; drift metrics catch shifts; outcome metrics catch harm.
- PSI below 0.1 stable, above 0.25 investigate.
- Alert on effect size, not p-value; with many features, expect $m\alpha$ false alarms.
- Reweight labelled reference data by $w(x)$ to estimate accuracy under covariate shift; check ESS.
- Reweighting is blind to concept drift; keep a small labelled sample.
- CUSUM finds small persistent shifts that single-day thresholds miss.
- Burn rate = bad fraction / $(1-\text{SLO})$; page on fast burns, ticket slow ones.
- Log serving features to detect training/serving skew.
- Canary, shadow, rollback and gated retraining.
