"""Generate one Colab-ready notebook per section from the runnable snippets in code/."""
import glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__)); from common import ROOT, code_body, snippets
os.chdir(ROOT); os.makedirs("notebooks", exist_ok=True)
REPO = "T31SHA/data-ml-handbook"
def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}
def py(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(True)}
SETUP = """# Setup: works in Colab or locally from the repo root
import os, subprocess, sys
if not os.path.exists("code") and not os.path.exists("../code"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/%s.git"], check=True)
    os.chdir("data-ml-handbook")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=False)
if os.path.exists("../code"): os.chdir("..")
os.chdir("code"); os.makedirs("data", exist_ok=True)
for prep in ["proj01_make_csv.py", "s02_load.py"]:          # shared datasets used by many snippets
    if not os.path.exists("data/housing.parquet"): subprocess.run([sys.executable, prep], check=True)
sys.path.insert(0, "../figures/src")""" % REPO
HOUSING_MODEL = """# Train a small housing pipeline for the serving example; reuse an existing model.
if not os.path.exists("data/house_model.joblib"):
    import joblib, pandas as pd
    from sklearn.compose import ColumnTransformer, make_column_selector as sel
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
    from lightgbm import LGBMRegressor
    from housing_feats import add_feats

    if not os.path.exists("data/housing_raw.csv"):
        subprocess.run([sys.executable, "proj01_make_csv.py"], check=True)
    df = pd.read_csv("data/housing_raw.csv").drop_duplicates()
    df["region"] = df["region"].str.strip().str.replace("socal", "SoCal").str.replace("norcal", "NorCal").str.replace("central", "Central")
    df["region"] = df["region"].str.replace("-inland", "-Inland").str.replace("-coast", "-Coast")
    y = df.pop("MedHouseVal")
    X_train, _, y_train, _ = train_test_split(df, y, test_size=0.2, random_state=42)
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
    preprocess = ColumnTransformer([
        ("num", numeric, sel(dtype_include="number")),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["region"]),
    ])
    model = Pipeline([
        ("feats", FunctionTransformer(add_feats)),
        ("pre", preprocess),
        ("model", LGBMRegressor(n_estimators=100, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=0)),
    ]).fit(X_train, y_train)
    joblib.dump(model, "data/house_model.joblib")
    print("trained and saved data/house_model.joblib")
else:
    print("using existing data/house_model.joblib")"""
n = 0
for p in sorted(glob.glob("content/*.md")):
    snips = snippets(p)
    if not snips: continue
    name = os.path.basename(p)[:-3]
    title = re.search(r"^# (.*)$", open(p).read(), re.M).group(1)
    cells = [md(f"# {title}\n\n[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
                f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name}.ipynb)\n\n"
                f"Runnable examples from **Data/ML Handbook** — section `{name}`. "
                f"Read the explanations in the [docs](https://t31sha.github.io/data-ml-handbook/handbook/{name}/)."),
             py(SETUP)]
    for s in snips:
        if name == "18_mlops" and s == "code/proj05_serve.py":
            cells += [md("### Prepare the housing model for the serving example"), py(HOUSING_MODEL)]
        cells += [md(f"### `{s}`"), py(code_body(s))]
        if name == "15_sql" and s == "code/s12a_seed.py":
            for query in sorted(glob.glob("code/sql/q[0-9][0-9]_*.sql")):
                qname = os.path.basename(query)
                sql = open(query).read().strip()
                run_query = (
                    "from IPython.display import display\n"
                    f"sql = {json.dumps(sql)}\n"
                    "result = None\n"
                    "for statement in sql.split(';'):\n"
                    "    if statement.strip():\n"
                    "        result = con.execute(statement)\n"
                    "display(result.df())"
                )
                cells += [md(f"### `{qname}` — query result"), py(run_query)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
          "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(f"notebooks/{name}.ipynb", "w"), indent=1); n += 1
print("notebooks:", n)
