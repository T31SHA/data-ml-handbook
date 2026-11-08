# How to Use This Guide

tagline: The map of the territory, the conventions used on every page, and the one diagram to remember.

## The end-to-end map

![](figures/pipeline.svg)

Every ML or data project moves through the same loop: **ingest → understand → clean → engineer → split → model → evaluate → ship → monitor → retrain**. The sections follow that loop, then go deeper into the mathematics, the specialised domains (LLMs, vision, time series, recommender systems) and the data platform underneath it all.

| Part | Sections | Read it when you need to… |
|---|---|---|
| Foundations | 01 Python stack · 02 CSV→model workflow · 03 worked project · 04 visualisation | go from a file to a trustworthy baseline quickly |
| Mathematics | 05 linear algebra · 06 calculus & optimisation · 07 probability · 08 statistics · 09 Bayesian inference · 10 experimentation · 11 causal inference | understand *why* algorithms work, derive gradients, run experiments |
| Machine learning | 12 classical ML · 13 evaluation & tuning · 14 deep learning · 15 architectures | choose, train, tune and diagnose models |
| AI engineering | 16 LLM engineering · 17 LLM fine-tuning, evaluation & retrieval · 18 applied AI · 19 forecasting · 20 recommender systems | build RAG/agents, CV, RL, recsys, forecasting, anomaly detection, fair & explainable systems |
| Data engineering | 21 SQL · 22 foundations · 23 data modeling · 24 Spark/Kafka/Airflow/dbt · 25 distributed systems | design pipelines, warehouses and lakehouses |
| Production | 26 MLOps & system design · 27 monitoring · 28 debugging playbooks · 29 platform toolbox | ship, monitor and fix systems in production |
| Decisions & recall | 30 decision flowcharts · 31 reference, glossary, interview · 32 problem sets · Index | decide fast, revise fast, find anything |

## Paths

Each path starts with this orientation chapter. Chapter numbers below match the handbook contents.

### First ML project

**Prerequisites:** basic Python syntax; no prior machine-learning experience is required. If Python is new, spend time with chapter 01 first.

1. 00 · How to Use This Guide
2. 01 · Python, NumPy, pandas, Polars & DuckDB
3. 02 · From CSV to Model: The Workflow
4. 03 · Worked Project: California Housing, End to End
5. 12 · Classical Machine Learning
6. 13 · Evaluation, Validation & Tuning

### Interview refresher

**Prerequisites:** working Python and basic algebra. Chapters 05–08 refresh the mathematics and statistics used later.

1. 00 · How to Use This Guide
2. 05 · Linear Algebra
3. 06 · Calculus & Optimisation
4. 07 · Probability, Information Theory & Discrete Maths
5. 08 · Statistics, Experimentation & Causal Inference
6. 09 · Bayesian Inference in Practice
7. 10 · Experimentation and A/B Testing at Scale
8. 11 · Causal Inference in Practice
9. 12 · Classical Machine Learning
10. 13 · Evaluation, Validation & Tuning
11. 14 · Deep Learning Foundations
12. 15 · Architectures: CNNs, RNNs, Transformers
13. 21 · SQL for Analytics & Engineering
14. 31 · Reference: Formula Sheet, Interview Bank & Glossary
15. 32 · Interview Problem Sets with Solutions

### Production and data engineering

**Prerequisites:** basic Python and elementary SQL. Use chapters 01 and 21 as refreshers if needed.

1. 00 · How to Use This Guide
2. 01 · Python, NumPy, pandas, Polars & DuckDB
3. 02 · From CSV to Model: The Workflow
4. 21 · SQL for Analytics & Engineering
5. 22 · Data Engineering Foundations
6. 23 · Data Modeling for Analytics
7. 24 · Spark, Kafka, Airflow & dbt
8. 25 · Distributed Data Systems
9. 26 · MLOps & Production ML System Design
10. 27 · ML Monitoring and Reliability
11. 28 · Debugging Playbooks
12. 29 · Platform Toolbox: Git, Docker, Kubernetes, Cloud, Linux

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
