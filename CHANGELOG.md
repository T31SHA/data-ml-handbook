# Changelog
All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com), versioning: [SemVer](https://semver.org).

## [Unreleased]
### Added
- Data Analysis in Practice, Computer Vision in Depth and NLP Fundamentals chapters, covering analytical workflow and KPI/cohort/funnel reasoning; core vision geometry, detection, segmentation and deployment; and pre-LLM text processing, sparse baselines, sequence labelling, evaluation and multilingual considerations.
- 6 seeded, CPU-only executed examples (`code/n16`–`n21`) with captured outputs for cohort retention, funnels, text classification, BIO span evaluation, convolution geometry and overlap metrics.
### Changed
- Expanded the handbook to 36 chapters and updated the ordered navigation, reader map, README chapter list, generated docs homepage and notebooks.
### Changed
- Corrected regression metric definitions, the AIPW standard error, and LLaMA-2 tokenizer classification; housing EDA now follows a dedupe-then-split protocol and uses training data for target analysis.
- Generated SQL result cells and a lightweight housing model setup in the Colab notebooks; docs homepage chapter list now comes from `mkdocs.yml`.
- Clarified CI output checks and added reader paths for project, interview and production/data engineering readers.
### Added
- Numeric output checks for selected deterministic scripts.
- ML Monitoring and Reliability chapter expanded: data contracts and input checks, multiple-testing control for feature drift, label-free performance estimation under covariate shift (importance weighting, effective sample size), calibration monitoring (ECE), CUSUM change detection, error-budget burn-rate alerting, training/serving skew and an incident-response sequence.
- 2 new executed snippets: `code/n12_shift_estimate.py`, `code/n13_cusum.py`.
- Recommender Systems chapter expanded: implicit ALS objective and the $Y^\top Y$ speed-up, BPR gradient and negative sampling, time-based evaluation against a popularity baseline, the log-Q correction for in-batch softmax, and cold start with exploration traffic.
- 2 new executed snippets: `code/n14_implicit_mf.py`, `code/n15_logq.py`.

## [2.0.0] - 2026-10-29
### Added
- Ten new chapters: Bayesian Inference in Practice; Experimentation and A/B Testing at Scale; Causal Inference in Practice; LLM Fine-Tuning, Evaluation and Retrieval in Depth; Time Series Forecasting in Depth; Recommender Systems in Depth; Data Modeling for Analytics; Distributed Data Systems; ML Monitoring and Reliability; Interview Problem Sets with Solutions.
- 11 new executed snippets (`code/n01`–`n11`), 6 new figures (`figures/src/figs_v2.py`), 113 new typeset formulas.
### Changed
- Book typesetting redesigned: serif text face (Source Serif), near-monochrome palette with one ink-blue accent, plain title page, quiet running heads and folios, rule-based callouts, booktabs-style tables, greyscale code highlighting.
- Orientation chapter and decision-flowchart cross-references renumbered for 33 chapters.
- README simplified: no emoji or banner, one row of flat neutral badges.

## [1.0.0] - 2026-10-29
### Added
- 23 sections (00–22): Python/pandas/Polars/DuckDB, CSV→model workflow, end-to-end California Housing project, visualisation, linear algebra, calculus & optimisation, probability & information theory, statistics & causal inference, classical ML, evaluation & tuning, deep learning (PyTorch + Keras), CNN/RNN/Transformer architectures, LLM engineering (KV cache, LoRA, RAG, guardrails), applied AI, SQL, data engineering, Spark/Kafka/Airflow/dbt, MLOps, debugging playbooks, platform toolbox, decision flowcharts, reference (formula sheet, interview bank, glossary).
- 89 figures with generator scripts; 768 MathJax-typeset formulas; 50 executed snippets; 18 Colab notebooks.
- PDF pipeline (MathJax → WeasyPrint), MkDocs Material site, CI, Pages deploy and release workflows.
