import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")  # simpan grafik ke file, tanpa membuka jendela
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import joblib

from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

from utils import (clean_features, Winsorizer, DROP_COLS, TARGET, NUM_COLS, CAT_COLS)

RS = 42
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=130)
    plt.close()


def slug(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_").lower()


# =============================================================
# 1. EDA
# =============================================================
df = pd.read_csv("data/UAS_DS_BENGKOD.csv")

print("=== 5 BARIS PERTAMA ===")
print(df.head())
print("\n=== INFO ===")
df.info()
print("\n=== DESCRIBE ===")
desc = df.describe(include="all").T
print(desc)
desc.to_csv(f"{OUT}/eda_describe.csv")

miss = (df.isna().mean() * 100).sort_values(ascending=False)
print("\n=== MISSING VALUE (%) ===")
print(miss[miss > 0])
miss.plot(kind="bar", figsize=(12, 4), title="Missing value (%)")
plt.ylabel("%")
save_fig("eda_missing.png")

print("\n=== KUALITAS DATA ===")
print("Duplikat baris:", df.duplicated().sum())
print("Duplikat id_peserta:", df["id_peserta"].duplicated().sum())
for c in df.select_dtypes(exclude="number").columns:
    if c not in ["id_peserta", "tanggal_daftar"]:
        print(f"\n-- {c} --")
        print(df[c].value_counts(dropna=False).head(15))
print("\nMin/Max numerik (cek nilai tak wajar):")
print(df.select_dtypes("number").describe().T[["min", "max"]])

print("\n=== DISTRIBUSI TARGET ===")
print(df[TARGET].value_counts())
print(df[TARGET].value_counts(normalize=True))
df[TARGET].value_counts().plot(kind="bar", title="Distribusi target")
save_fig("eda_target.png")

plt.figure(figsize=(11, 8))
sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Korelasi fitur numerik")
save_fig("eda_korelasi.png")

# =============================================================
# Helper evaluasi
# =============================================================
results = {}


def evaluate(name, model, Xte, yte):
    p = model.predict(Xte)
    results[name] = {
        "Accuracy": accuracy_score(yte, p),
        "Precision": precision_score(yte, p),
        "Recall": recall_score(yte, p),
        "F1": f1_score(yte, p),
    }
    ConfusionMatrixDisplay(confusion_matrix(yte, p)).plot(cmap="Blues")
    plt.title(name)
    save_fig(f"cm_{slug(name)}.png")
    print(f"{name}: { {k: round(v, 4) for k, v in results[name].items()} }")


def make_models(balanced=False):
    cw = "balanced" if balanced else None
    return {
        "Konvensional (DT)": DecisionTreeClassifier(random_state=RS, class_weight=cw),
        "Bagging (RF)": RandomForestClassifier(n_estimators=200, random_state=RS,
                                               n_jobs=-1, class_weight=cw),
        "Voting (LR+KNN+DT)": VotingClassifier([
            ("lr", LogisticRegression(max_iter=2000, class_weight=cw)),
            ("knn", KNeighborsClassifier()),
            ("dt", DecisionTreeClassifier(random_state=RS, class_weight=cw)),
        ], voting="soft"),
    }


# =============================================================
# 2. DIRECT MODELING
# =============================================================
print("\n\n######## SKENARIO 1: DIRECT ########")
y = df[TARGET]
X = df.drop(columns=TARGET)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)


def direct_prep(A, B):
    A, B = A.copy(), B.copy()
    for c in A.columns:
        if is_numeric_dtype(A[c]):
            med = A[c].median()
            A[c] = A[c].fillna(med)
            B[c] = B[c].fillna(med)
        else:
            le = LabelEncoder().fit(pd.concat([A[c], B[c]]).astype(str))
            A[c] = le.transform(A[c].astype(str))
            B[c] = le.transform(B[c].astype(str))
    return A, B


Xd_tr, Xd_te = direct_prep(X_tr, X_te)
for n, m in make_models().items():
    m.fit(Xd_tr, y_tr)
    evaluate(f"Direct | {n}", m, Xd_te, y_te)

# =============================================================
# 3. PREPROCESSING (Pipeline, tanpa data leakage)
# =============================================================
print("\n\n######## SKENARIO 2: PREPROCESSING ########")
df2 = df.drop_duplicates(subset=[c for c in df.columns if c != "id_peserta"]).reset_index(drop=True)
y2 = df2[TARGET]
X2 = df2.drop(columns=[TARGET] + DROP_COLS)
X2_tr, X2_te, y2_tr, y2_te = train_test_split(X2, y2, test_size=0.2, stratify=y2, random_state=RS)


def build_pipe(clf):
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("win", Winsorizer()),
                    ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                          min_frequency=50, sparse_output=False))])
    ct = ColumnTransformer([("num", num, NUM_COLS), ("cat", cat, CAT_COLS)])
    return Pipeline([("clean", FunctionTransformer(clean_features)),
                     ("prep", ct),
                     ("clf", clf)])


for n, m in make_models(balanced=True).items():
    pipe = build_pipe(m).fit(X2_tr, y2_tr)
    evaluate(f"Preprocessing | {n}", pipe, X2_te, y2_te)

# =============================================================
# 4. HYPERPARAMETER TUNING
# =============================================================
print("\n\n######## SKENARIO 3: TUNING ########")
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RS)
grids = {
    "Konvensional (DT)": {"clf__max_depth": [3, 5, 8, 12, None],
                          "clf__min_samples_leaf": [1, 5, 10, 20],
                          "clf__criterion": ["gini", "entropy"]},
    "Bagging (RF)": {"clf__n_estimators": [100, 200, 300],
                     "clf__max_depth": [8, 12, 20, None],
                     "clf__min_samples_leaf": [1, 3, 5],
                     "clf__max_features": ["sqrt", 0.5]},
    "Voting (LR+KNN+DT)": {"clf__lr__C": [0.1, 1, 10],
                           "clf__knn__n_neighbors": [5, 11, 21],
                           "clf__dt__max_depth": [5, 8, 12],
                           "clf__dt__min_samples_leaf": [5, 10, 20]},
}

best_models = {}
for n, m in make_models(balanced=True).items():
    rs = RandomizedSearchCV(build_pipe(m), grids[n], n_iter=12, scoring="f1",
                            cv=cv, n_jobs=-1, random_state=RS, verbose=1)
    rs.fit(X2_tr, y2_tr)
    print(f"{n} | best params: {rs.best_params_} | CV F1: {rs.best_score_:.4f}")
    best_models[n] = rs.best_estimator_
    evaluate(f"Tuning | {n}", rs.best_estimator_, X2_te, y2_te)

# =============================================================
# 5. PERBANDINGAN 9 MODEL
# =============================================================
print("\n\n######## PERBANDINGAN 9 MODEL ########")
comp = pd.DataFrame(results).T.round(4)
print(comp.sort_values("F1", ascending=False))
comp.to_csv(f"{OUT}/perbandingan_9_model.csv")
comp["F1"].sort_values().plot(kind="barh", figsize=(8, 5), title="F1-score 9 model")
save_fig("perbandingan_f1.png")

tuning_keys = [k for k in comp.index if k.startswith("Tuning")]
best_key = comp.loc[tuning_keys, "F1"].idxmax()
best_name = best_key.split("| ")[1]
best_pipe = best_models[best_name]
print("\nModel terbaik (skenario tuning):", best_name)
print("Model terbaik keseluruhan (F1):", comp["F1"].idxmax())

# Feature importance
clf = best_pipe.named_steps["clf"]
names = best_pipe.named_steps["prep"].get_feature_names_out()
if hasattr(clf, "feature_importances_"):
    fi = pd.Series(clf.feature_importances_, index=names)
else:  # Voting -> pakai Decision Tree di dalamnya
    fi = pd.Series(clf.named_estimators_["dt"].feature_importances_, index=names)
fi = fi.sort_values(ascending=False).head(15)
print("\nTop 15 feature importance:\n", fi)
fi.sort_values().plot(kind="barh", figsize=(8, 6), title="Top 15 Feature Importance")
save_fig("feature_importance.png")

# =============================================================
# 6. SIMPAN MODEL UNTUK STREAMLIT
# =============================================================
cl = clean_features(X2_tr)
cat_opts = {c: sorted(cl[c].dropna().unique().tolist()) for c in CAT_COLS}
num_info = {c: (float(cl[c].min()), float(cl[c].max()), float(cl[c].median())) for c in NUM_COLS}

joblib.dump({
    "pipeline": best_pipe,
    "cat_opts": cat_opts,
    "num_info": num_info,
    "model_name": best_name,
    "metrics": results[best_key],
}, "model_pindah_kerja.joblib", compress=3)

print("\nSelesai. Model tersimpan: model_pindah_kerja.joblib | grafik & tabel: outputs/")