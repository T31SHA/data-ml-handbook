# Data Analysis in Practice

tagline: Turn a question into a defensible decision through careful exploration, metric design and clear communication.

## Start with a decision

An analysis is useful when it changes or confirms an action. Write the decision, unit of analysis, population, outcome, comparison and time window before opening a chart. Translate a broad prompt such as “retention fell” into a testable question: which signup cohorts, at what age, using which definition of active?

Keep the estimand stable. A user, account, order and session are different units; changing the unit changes the denominator. Record exclusions and the event-time window, and distinguish descriptive comparisons from causal claims. A segment with higher conversion is not necessarily caused by its treatment or product experience.

## A practical analysis loop

1. **Frame:** state the decision, owner, deadline and success metric.
2. **Specify:** define population, unit, event time, numerator, denominator and comparison.
3. **Validate:** check schema, grain, duplicates, missingness, ranges and joins against known totals.
4. **Explore:** inspect distributions, time trends, segments and relationships; form hypotheses, then test them on held-out data or a later period where appropriate.
5. **Quantify:** report effect size and uncertainty, not just a p-value. Check practical relevance and sensitivity to definitions.
6. **Recommend:** connect evidence to an action, caveats and a follow-up measurement plan.

Exploration informs questions but also creates multiple-comparison risk. Treat patterns found after trying many cuts as hypotheses until confirmed on new data or with a pre-specified analysis.

## EDA checklist

| Check | Questions |
|---|---|
| Grain and keys | What does one row represent? Are keys unique at that grain? |
| Coverage | Which dates, users, regions or products are absent? Is absence meaningful? |
| Missingness | Which fields are missing, for whom, and since when? Is missingness informative? |
| Distributions | Are values plausible? Are there spikes, long tails, censoring or unit errors? |
| Time | Are there weekday, seasonal, launch or instrumentation changes? |
| Relationships | Do trends persist within important segments? Are associations mechanically coupled through a denominator? |
| Data lineage | Do source counts and aggregates reconcile? Did joins multiply or drop records? |

Use robust summaries and plots appropriate to the data. The mean can hide skew and outliers; show quantiles or a log scale when meaningful, but retain interpretable units in the conclusion.

## Metric trees and KPI definitions

A metric tree decomposes an outcome into measurable drivers. For example,

$$\text{revenue}=\text{visitors}\times\text{conversion rate}\times\text{average order value}.$$

This identity separates volume, conversion and value. It is an accounting decomposition, not a causal model: changing one component may affect the others. Define each metric with its event, eligible population, deduplication rule, attribution window and refresh schedule. Pair a target metric with guardrails such as refunds, latency or complaints so an apparent gain cannot hide harm.

Rates need their denominator. For a rate $r=x/n$, report the numerator and eligible denominator alongside the rate, and account for clustering or repeated observations when calculating uncertainty. Do not compare a small segment's noisy rate with a large segment's stable rate as though precision were equal.

## Cohort retention

Assign each entity to an acquisition cohort and measure activity at a consistent age. For cohort $c$ and age $k$,

$$R_{c,k}=\frac{\#\{u: \operatorname{cohort}(u)=c,\;u\text{ active at age }k\}}{\#\{u: \operatorname{cohort}(u)=c\}}.$$

Use a complete cohort size denominator, define activity once, and mark immature cohort-age cells as unavailable rather than zero. Calendar-period retention answers a different question from age-based retention. A cohort table reveals lifecycle shape; it does not by itself explain why cohorts differ.

@@code code/n16_cohort_analysis.py@@
@@out code/out/n16_cohort_analysis.txt@@

## Funnel analysis

Define ordered steps and a valid time window, then choose whether the funnel is user-based (each person counted once) or event-based (repeated attempts count). Step conversion is $p_j=n_j/n_{j-1}$, where $n_j$ is the eligible population reaching step $j$. Overall conversion is the product of conditional step conversions only when the stages and populations align. A user may retry, skip, or return; document how that behavior is counted.

@@code code/n17_funnel_analysis.py@@
@@out code/out/n17_funnel_analysis.txt@@

Break funnel rates down by meaningful, pre-existing segments and inspect instrumentation before interpreting a drop. Conditioning on reaching a later step can select a non-comparable population, so segment differences are descriptive unless supported by a suitable experiment or causal design.

## Simpson's paradox and composition

An aggregate rate is a weighted average of segment rates. If the weights change, the aggregate can move in the opposite direction from every within-segment comparison. This is Simpson's paradox: always examine denominators and relevant strata before claiming a universal improvement. Stratification helps describe composition; causal adjustment still requires justified assumptions about confounding and selection.

## Communicate for the decision

Lead with the decision and the evidence that bears on it: metric definition, effect size, uncertainty, important segment differences and limitations. Use a chart with a clear title, units, time window and denominator. Make missing data and incomplete periods visible.

| Tool | Best fit | Main risk |
|---|---|---|
| Notebook | Exploration, reproducible calculations, methodological detail | Results can be hard to discover or refresh consistently |
| Tableau / Power BI dashboard | Shared monitoring, interactive slices, recurring KPIs | A dashboard can multiply ambiguous or unaudited metrics |

Keep a reproducible notebook or query behind dashboard measures, version metric definitions, and show data freshness. A dashboard supports monitoring; it rarely replaces the explanation of what changed and what action follows.

## Cheat card: Analysis

- Define the decision, grain, population, numerator, denominator and time window first.
- Validate joins, duplicate keys, missingness, coverage and source totals before modelling a story.
- Treat exploratory patterns as hypotheses; quantify effect size and uncertainty.
- Use age-aligned cohorts and explicit funnel eligibility rules.
- Inspect segment weights when aggregate and within-segment rates disagree.
- Communicate a recommendation, evidence, caveats and next measurement in one narrative.
