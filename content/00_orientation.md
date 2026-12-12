# How to Use This Guide

tagline: The map of the territory, the conventions used on every page, and the one diagram to remember.

## The end-to-end map

![](figures/pipeline.svg)

Every ML or data project moves through the same loop: **ingest → understand → clean → engineer → split → model → evaluate → ship → monitor → retrain**. The sections follow that loop, then go deeper into the mathematics, the specialised domains (LLMs, vision, time series, recommender systems) and the data platform underneath it all.

| Part | Sections | Read it when you need to… |
|---|---|---|
| Foundations | 01 Python stack · 02 CSV→model workflow · 03 worked project · 04 visualisation · 05 analysis in practice | understand data, define useful metrics and communicate evidence |
| Mathematics | 06 linear algebra · 07 calculus & optimisation · 08 probability · 09 statistics · 10 Bayesian · 11 experimentation · 12 causal inference | understand why algorithms work, derive gradients and design studies |
| Machine learning | 13 classical ML · 14 evaluation & tuning · 15 deep learning · 16 architectures · 17 computer vision · 18 NLP | choose, train, evaluate and diagnose models across modalities |
| AI engineering | 19 LLM engineering · 20 LLM adaptation · 21 applied AI · 22 forecasting · 23 recommender systems | build and evaluate language, vision, forecasting and ranking systems |
| Data engineering | 24 SQL · 25 foundations · 26 data modeling · 27 Spark/Kafka/Airflow/dbt · 28 distributed systems | design pipelines, warehouses and lakehouses |
| Production | 29 MLOps & system design · 30 monitoring · 31 debugging playbooks · 32 platform toolbox | ship, monitor and fix systems in production |
| Decisions & recall | 33 decision flowcharts · 34 reference, glossary, interview · 35 problem sets · Index | decide fast, revise fast and find anything |

## Paths

Each path starts with this orientation chapter. Chapter numbers below match the handbook contents.

### First ML project

**Prerequisites:** basic Python syntax; no prior machine-learning experience is required. If Python is new, spend time with chapter 01 first.

1. 00 · How to Use This Guide
2. 01 · Python, NumPy, pandas, Polars & DuckDB
3. 02 · From CSV to Model: The Workflow
4. 03 · Worked Project: California Housing, End to End
5. 13 · Classical Machine Learning
6. 14 · Evaluation, Validation & Tuning

### Interview refresher

**Prerequisites:** working Python and basic algebra. Chapters 06–09 refresh the mathematics and statistics used later.

1. 00 · How to Use This Guide
2. 06 · Linear Algebra
3. 07 · Calculus & Optimisation
4. 08 · Probability, Information Theory & Discrete Maths
5. 09 · Statistics, Experimentation & Causal Inference
6. 10 · Bayesian Inference in Practice
7. 11 · Experimentation and A/B Testing at Scale
8. 12 · Causal Inference in Practice
9. 13 · Classical Machine Learning
10. 14 · Evaluation, Validation & Tuning
11. 15 · Deep Learning Foundations
12. 16 · Architectures: CNNs, RNNs, Transformers
13. 22 · SQL for Analytics & Engineering
14. 32 · Reference: Formula Sheet, Interview Bank & Glossary
15. 33 · Interview Problem Sets with Solutions

### Production and data engineering

**Prerequisites:** basic Python and elementary SQL. Use chapters 01 and 22 as refreshers if needed.

1. 00 · How to Use This Guide
2. 01 · Python, NumPy, pandas, Polars & DuckDB
3. 02 · From CSV to Model: The Workflow
4. 22 · SQL for Analytics & Engineering
5. 23 · Data Engineering Foundations
6. 24 · Data Modeling for Analytics
7. 25 · Spark, Kafka, Airflow & dbt
8. 26 · Distributed Data Systems
9. 27 · MLOps & Production ML System Design
10. 28 · ML Monitoring and Reliability
11. 29 · Debugging Playbooks
12. 30 · Platform Toolbox: Git, Docker, Kubernetes, Cloud, Linux

## Conventions

!!! intuition "Intuition"
    The plain-language idea. If you only read one box, read this one.

!!! derivation "Derivation"
    The maths, step by step, so you can re-derive it in an interview or debug an implementation.

!!! example "Worked example"
    A tiny numeric example you can check by hand.

!!! pitfall "Pitfall"
    A mistake that silently produces wrong results. These are the expensive ones.

!!! tip "Pro tip"
    What experienced practitioners do differently.

!!! rule "Rule of thumb"
    A sane default that is right most of the time.

!!! interview "Interview question"
    A frequently asked question with a crisp model answer.

**Code listings.** Every Python and SQL listing marked with an *Output* panel was executed on the build machine (Python 3.13, scikit-learn, LightGBM, XGBoost, PyTorch 2 (CPU), TensorFlow 2 / Keras 3, DuckDB, Polars, statsmodels, MLflow, pandera). The output shown is the real output. Listings for cluster tools (Spark, Kafka, Airflow, dbt, Kubernetes) are reference syntax and are labelled as not executed.

**Notation.** Scalars $x$, vectors $\mathbf{x}$ (column by default), matrices $X$, transpose $X^\top$, data matrix $X \in \mathbb{R}^{n \times d}$ ($n$ rows/samples, $d$ features), parameters $\mathbf{w}, \theta$, prediction $\hat{y}$, loss $\mathcal{L}$, learning rate $\eta$, expectation $\mathbb{E}$, probability $P$, normal $\mathcal{N}(\mu, \sigma^2)$, indicator $\mathbb{1}[\cdot]$, element-wise product $\odot$.

## The ten commandments of applied ML

1. **Define the decision first.** What action will a prediction trigger, what does each error type cost, and what is the baseline?
2. **Split before you look.** Hold out the test set before EDA-driven choices; split by time or by group when the data has that structure.
3. **Fit every transformation on training data only.** Put it in a pipeline.
4. **Beat a dumb baseline** on the right metric, with a confidence interval.
5. **Start simple** (linear / gradient boosting / pretrained model) and add complexity only when validation says so.
6. **Look at the errors**, slice by slice, not just at the aggregate metric.
7. **Touch the test set once.**
8. **Make it reproducible:** versioned data, code, config, seeds, environment.
9. **Ship with monitoring:** data quality, drift, performance, latency, cost.
10. **Write it down:** model card, data lineage, assumptions, known failure modes.
