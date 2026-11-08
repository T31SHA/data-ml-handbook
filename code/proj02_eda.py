# HIDE
import warnings; warnings.filterwarnings("ignore"); import sys; sys.path.insert(0, "../figures/src")
from figstyle import *
# ENDHIDE
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
df = pd.read_csv("data/housing_raw.csv")
print("shape:", df.shape, "| duplicates:", df.duplicated().sum())
print("missing %:\n", (df.isna().mean() * 100).round(2)[lambda s: s > 0].to_string())
print("region labels:", sorted(df.region.unique()))
df = df.drop_duplicates()
df["region"] = df["region"].str.strip().str.replace("socal", "SoCal").str.replace("norcal", "NorCal").str.replace("central", "Central")
df["region"] = df["region"].str.replace("-inland", "-Inland").str.replace("-coast", "-Coast")
train, test = train_test_split(df, test_size=0.2, random_state=42)
print("deduplicated rows:", len(df), "| train:", len(train), "| test:", len(test))
print("training feature summary:\n", train.describe().T[["mean", "std", "min", "50%", "max"]].round(2).to_string())
print("training target summary:\n", train["MedHouseVal"].describe().round(2).to_string())
print("training target capped at 5.0 (= $500k):", (train.MedHouseVal >= 5.0).mean().round(3))
print("training corr with target:\n", train.corr(numeric_only=True)["MedHouseVal"].drop("MedHouseVal").sort_values().round(3).to_string())
# HIDE
f, axs = plt.subplots(1, 3, figsize=(12, 3.6))
sc = axs[0].scatter(train.Longitude, train.Latitude, c=train.MedHouseVal, s=2, cmap="viridis"); axs[0].set_title("Geography: training prices by location"); f.colorbar(sc, ax=axs[0], label="MedHouseVal ($100k)")
axs[0].set_xlabel("longitude"); axs[0].set_ylabel("latitude")
axs[1].hist(train.MedHouseVal, bins=60, color=T); axs[1].axvline(5, color=R, ls="--"); axs[1].set_title("Training target distribution")
axs[2].scatter(train.MedInc, train.MedHouseVal, s=2, alpha=.25, color=I); axs[2].set_title("Training data: income vs price"); axs[2].set_xlabel("MedInc ($10k)"); axs[2].set_ylabel("MedHouseVal")
save(f, "proj_eda")
# ENDHIDE
