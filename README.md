<div align="center">

<br>

# Data, ML &amp; AI Engineering Handbook

**From a raw CSV to production systems: the mathematics, the code, and the judgement in between.**

<sub>36 chapters &nbsp;·&nbsp; 95 figures &nbsp;·&nbsp; 72 executed code listings</sub>

<br><br>

[![CI](https://img.shields.io/github/actions/workflow/status/T31SHA/data-ml-handbook/ci.yml?branch=main&label=ci&style=flat-square&color=555555)](https://github.com/T31SHA/data-ml-handbook/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/T31SHA/data-ml-handbook?label=release&style=flat-square&color=555555)](https://github.com/T31SHA/data-ml-handbook/releases/latest)
[![Code: MIT](https://img.shields.io/badge/code-MIT-555555?style=flat-square)](LICENSE)
[![Content: CC BY 4.0](https://img.shields.io/badge/content-CC%20BY%204.0-555555?style=flat-square)](LICENSE-CONTENT)
[![Stars](https://img.shields.io/github/stars/T31SHA/data-ml-handbook?style=social)](https://github.com/T31SHA/data-ml-handbook/stargazers)

**[Read online](https://t31sha.github.io/data-ml-handbook/)** &nbsp;&nbsp;|&nbsp;&nbsp; **[Choose a reading path](content/00_orientation.md#paths)** &nbsp;&nbsp;|&nbsp;&nbsp; **[Download the PDF](https://github.com/T31SHA/data-ml-handbook/releases/latest)** &nbsp;&nbsp;|&nbsp;&nbsp; **[Open the notebooks](notebooks/)**

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)&nbsp;![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)&nbsp;![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)&nbsp;![Polars](https://img.shields.io/badge/Polars-CD792C?style=for-the-badge&logo=polars&logoColor=white)&nbsp;![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)&nbsp;![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)&nbsp;![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)&nbsp;![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)&nbsp;![SQL](https://img.shields.io/badge/SQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)&nbsp;![Apache Spark](https://img.shields.io/badge/Apache%20Spark-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)&nbsp;![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white)&nbsp;![MkDocs Material](https://img.shields.io/badge/MkDocs%20Material-526CFE?style=for-the-badge&logo=materialformkdocs&logoColor=white)&nbsp;![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)

<br><br>

</div>

---

## Why this handbook

Most references give you either the theory or the code. This one gives you both, in the same order every time: **intuition, derivation, a worked numeric example, runnable code with its real output, when to use it, and where it breaks.** It is written to be read cover to cover, kept open beside an editor, and trusted in an interview.

<table>
<tr>
<td width="25%" valign="top"><b>Derived, not asserted</b><br><sub>Every key result is worked through step by step, from linear algebra to DPO.</sub></td>
<td width="25%" valign="top"><b>Code that actually ran</b><br><sub>CI runs every snippet. It compares numeric output to the published output (relative tolerance 1e-3) for <code>n03_ipw_aipw</code>, <code>n04_did</code>, <code>n08_scd2</code> and <code>s08_metrics</code>.</sub></td>
<td width="25%" valign="top"><b>Built for production</b><br><sub>Monitoring, drift, data modeling, distributed systems and debugging playbooks.</sub></td>
<td width="25%" valign="top"><b>Interview ready</b><br><sub>Problem sets with full solutions across probability, statistics, ML, SQL and design.</sub></td>
</tr>
</table>

| Area | What you get |
|---|---|
| Foundations | Python data stack, linear algebra, calculus, probability, information theory |
| Statistics | Inference, Bayesian methods and MCMC, A/B testing at scale, causal inference |
| Machine learning | Classical ML, evaluation and tuning, deep learning, CNNs, RNNs, Transformers |
| AI and LLMs | LLM engineering, fine-tuning (SFT, DPO), retrieval and RAG evaluation, applied AI |
| Data engineering | SQL, dimensional modeling, Spark, Kafka, Airflow, dbt, distributed systems |
| Production | MLOps, monitoring and drift, debugging playbooks, platform toolbox |

---

## Contents

<sub>Thirty-six chapters in reading order. Chapters with a Colab link have a runnable notebook.</sub>

| # | Chapter | Read |
|---|---|---|
| 00 | [How to Use This Guide](content/00_orientation.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/00_orientation/) |
| 01 | [Python, NumPy, pandas, Polars & DuckDB](content/01_python.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/01_python/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/01_python.ipynb) |
| 02 | [From CSV to Model: The Workflow](content/02_workflow.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/02_workflow/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/02_workflow.ipynb) |
| 03 | [Worked Project: California Housing, End to End](content/03_project.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/03_project/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/03_project.ipynb) |
| 04 | [Data Visualisation](content/04_viz.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/04_viz/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/04_viz.ipynb) |
| 05 | [Data Analysis in Practice](content/04b_data_analysis.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/04b_data_analysis/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/04b_data_analysis.ipynb) |
| 06 | [Linear Algebra](content/05_linalg.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/05_linalg/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/05_linalg.ipynb) |
| 07 | [Calculus & Optimisation](content/06_calculus.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/06_calculus/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/06_calculus.ipynb) |
| 08 | [Probability, Information Theory & Discrete Maths](content/07_probability.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/07_probability/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/07_probability.ipynb) |
| 09 | [Statistics, Experimentation & Causal Inference](content/08_statistics.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/08_statistics/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/08_statistics.ipynb) |
| 10 | [Bayesian Inference in Practice](content/08b_bayesian.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/08b_bayesian/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/08b_bayesian.ipynb) |
| 11 | [Experimentation and A/B Testing at Scale](content/08c_experimentation.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/08c_experimentation/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/08c_experimentation.ipynb) |
| 12 | [Causal Inference in Practice](content/08d_causal.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/08d_causal/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/08d_causal.ipynb) |
| 13 | [Classical Machine Learning](content/09_classical_ml.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/09_classical_ml/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/09_classical_ml.ipynb) |
| 14 | [Evaluation, Validation & Tuning](content/10_evaluation.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/10_evaluation/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/10_evaluation.ipynb) |
| 15 | [Deep Learning Foundations](content/11_deep_learning.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/11_deep_learning/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/11_deep_learning.ipynb) |
| 16 | [Architectures: CNNs, RNNs, Transformers](content/12_architectures.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/12_architectures/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/12_architectures.ipynb) |
| 17 | [Computer Vision in Depth](content/12b_computer_vision.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/12b_computer_vision/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/12b_computer_vision.ipynb) |
| 18 | [NLP Fundamentals](content/12c_nlp.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/12c_nlp/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/12c_nlp.ipynb) |
| 19 | [LLM Engineering](content/13_llm_engineering.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/13_llm_engineering/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/13_llm_engineering.ipynb) |
| 20 | [LLM Fine-Tuning, Evaluation and Retrieval in Depth](content/13b_llm_adaptation.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/13b_llm_adaptation/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/13b_llm_adaptation.ipynb) |
| 21 | [Applied AI: Vision, Generative, RL, RecSys, Time Series, Anomalies, Fairness](content/14_applied_ai.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/14_applied_ai/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/14_applied_ai.ipynb) |
| 22 | [Time Series Forecasting in Depth](content/14b_time_series.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/14b_time_series/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/14b_time_series.ipynb) |
| 23 | [Recommender Systems in Depth](content/14c_recsys.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/14c_recsys/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/14c_recsys.ipynb) |
| 24 | [SQL for Analytics & Engineering](content/15_sql.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/15_sql/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/15_sql.ipynb) |
| 25 | [Data Engineering Foundations](content/16_data_engineering.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/16_data_engineering/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/16_data_engineering.ipynb) |
| 26 | [Data Modeling for Analytics](content/16b_data_modeling.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/16b_data_modeling/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/16b_data_modeling.ipynb) |
| 27 | [Spark, Kafka, Airflow & dbt](content/17_big_data_tools.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/17_big_data_tools/) |
| 28 | [Distributed Data Systems](content/17b_distributed.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/17b_distributed/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/17b_distributed.ipynb) |
| 29 | [MLOps & Production ML System Design](content/18_mlops.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/18_mlops/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/18_mlops.ipynb) |
| 30 | [ML Monitoring and Reliability](content/18b_monitoring.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/18b_monitoring/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/18b_monitoring.ipynb) |
| 31 | [Debugging Playbooks](content/19_debugging.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/19_debugging/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/19_debugging.ipynb) |
| 32 | [Platform Toolbox: Git, Docker, Kubernetes, Cloud, Linux](content/20_platform.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/20_platform/) |
| 33 | [Decision Flowcharts](content/21_decisions.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/21_decisions/) |
| 34 | [Reference: Formula Sheet, Interview Bank & Glossary](content/22_reference.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/22_reference/) |
| 35 | [Interview Problem Sets with Solutions](content/22b_problem_sets.md) | [Docs](https://t31sha.github.io/data-ml-handbook/handbook/22b_problem_sets/) · [Colab](https://colab.research.google.com/github/T31SHA/data-ml-handbook/blob/main/notebooks/22b_problem_sets.ipynb) |
---

## Quickstart

**Just read it:** [online docs](https://t31sha.github.io/data-ml-handbook/) or the [latest PDF release](https://github.com/T31SHA/data-ml-handbook/releases/latest).

**Run the examples locally:**

```bash
git clone https://github.com/T31SHA/data-ml-handbook.git && cd data-ml-handbook
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test            # executes every snippet in code/ (≈4 min on a laptop CPU)
```

Or open any notebook in [`notebooks/`](notebooks/) with one click in Google Colab.

## Build it yourself

| Command | What it does |
|---|---|
| `make pdf` | Renders math with MathJax (Node) → HTML → PDF via WeasyPrint → `dist/Data-ML-Handbook.pdf` |
| `make docs` / `make serve` | Builds / live-serves the MkDocs Material site |
| `make test` | Runs all snippets with pytest |
| `make outputs` | Re-executes snippets and refreshes the outputs printed in the book |
| `make figures` | Regenerates all figures from `figures/src/` |
| `make notebooks` | Regenerates Colab notebooks from `code/` |

Requirements: Python ≥ 3.10, Node ≥ 18, Graphviz (for flowcharts) and the WeasyPrint system libraries (Pango). On Ubuntu:
`sudo apt install graphviz libpango-1.0-0 libpangoft2-1.0-0 fonts-dejavu`. Source Serif 4, Fira Sans and IBM Plex Mono are used if installed (`make fonts`).

## Repository layout

```
content/      numbered Markdown sections — the single source of truth
figures/      SVG/PNG figures  ·  figures/src/ = the scripts that draw them
code/         runnable snippets (+ sql/, out/ = captured outputs shown in the book)
notebooks/    Colab-ready notebooks, one per section (generated)
build/        PDF pipeline: build_pdf.py, style.css, cover.html, MathJax renderer
docs/         MkDocs Material site (handbook pages are generated from content/)
tests/        pytest suite that executes every snippet and checks every include
```

---

## Star history

[![Star History Chart](https://api.star-history.com/svg?repos=T31SHA/data-ml-handbook&type=Date)](https://star-history.com/#T31SHA/data-ml-handbook&Date)

---

## Contributing

Found an error, a clearer derivation, or a missing topic? Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md),
pick a [`good first issue`](https://github.com/T31SHA/data-ml-handbook/labels/good%20first%20issue), and check the [ROADMAP](ROADMAP.md).
Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Citation

If this handbook helps your work or teaching, please cite it (see [CITATION.cff](CITATION.cff)):

```bibtex
@misc{abdi2026datamlhandbook,
  author = {Abdi, Sharahbil Mohamed},
  title  = {Data/ML Handbook: The Elite Field Guide},
  year   = {2026},
  url    = {https://github.com/T31SHA/data-ml-handbook}
}
```

## License

Code (`code/`, `build/`, `figures/src/`, `tests/`) is [MIT](LICENSE). Written content and figures are [CC BY 4.0](LICENSE-CONTENT).

---

<div align="center"><sub>Written and maintained by <b>Sharahbil Mohamed Abdi</b>, Data/ML Engineer &nbsp;·&nbsp; <a href="https://github.com/T31SHA">@T31SHA</a><br>If it helped you, a star helps others find it.</sub></div>
