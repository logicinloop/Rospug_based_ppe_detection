# -*- coding: utf-8 -*-
"""
LANN (Lifestyle Attention Neural Network) - full pipeline
=========================================================

What this script does, start to finish
--------------------------------------
1. Loads YOUR balanced multi-disease CSV and trains 6 models
   (Logistic Regression, Decision Tree, Random Forest, XGBoost, Standard DNN, LANN)
   for diabetes, PCOS and thyroid (same features / cleaning / 70-15-15 split as your notebook).
2. Runs the SAME 6 models on 2 external diabetes datasets
      - BRFSS 2015 Diabetes Health Indicators (CDC, via Kaggle)   -> lifestyle features
      - UCI Early Stage Diabetes Risk Prediction (520 patients)   -> questionnaire features
3. Reports Accuracy, Precision, Recall/Sensitivity, Specificity, F1, ROC-AUC (+95% bootstrap CI),
   PR-AUC, Balanced Accuracy, MCC, confusion matrices, ROC curves, 5-fold CV (mean +/- SD),
   LANN attention weights.
4. Builds a comparison table against 3 published papers.

Run in Google Colab (recommended)
---------------------------------
    !pip install -q xgboost tensorflow scikit-learn pandas matplotlib seaborn shap
    # upload the 3 CSV files into /content (left sidebar -> Files), then:
    !python lann_full_pipeline.py
    # quick smoke test (few epochs, no cross-validation):
    !python lann_full_pipeline.py --quick

Everything is written to ./results/
"""

import os
import sys
import json
import time
import argparse
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, balanced_accuracy_score,
                             matthews_corrcoef, confusion_matrix, roc_curve)

warnings.filterwarnings("ignore")

# Optional libraries -------------------------------------------------------
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False
    print("[warn] xgboost not installed -> XGBoost will be skipped (pip install xgboost)")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Model, Sequential
    from tensorflow.keras.layers import Input, Dense, Dropout, Multiply
    from tensorflow.keras.callbacks import EarlyStopping
    HAS_TF = True
except Exception:
    HAS_TF = False
    print("[warn] tensorflow not installed -> Standard DNN and LANN will be skipped "
          "(pip install tensorflow)")

SEED = 42
np.random.seed(SEED)
EXTRA_MODELS = False   # set by --extra-models

# ---------------------------------------------------------------------------
# 0. CONFIG
# ---------------------------------------------------------------------------
DEFAULTS = dict(
    own_csv="balanced_multidisease_model_dataset.csv",
    brfss_csv="diabetes_binary_5050split_health_indicators_BRFSS2015.csv",
    uci_csv="diabetes_data_upload.csv",
    out_dir="results",
)

# Published numbers used in the comparison table (taken from each paper's abstract/results).
# These are MetS papers (different disease from diabetes) -> report as context, not as a head-to-head.
PAPERS = [
    dict(Source="Nguyen & Zhang 2025, arXiv:2503.04137 (SAME BRFSS file, 21 features, 80/20 split)",
         Task="Diabetes/prediabetes", Data="BRFSS 2015 balanced, n=70,692",
         Model="Logistic regression", Features="all 21 survey features",
         Accuracy=0.75, ROC_AUC=np.nan, Sensitivity=0.76, Specificity=0.73),
    dict(Source="Nguyen & Zhang 2025, arXiv:2503.04137 (SAME BRFSS file, 21 features, 80/20 split)",
         Task="Diabetes/prediabetes", Data="BRFSS 2015 balanced, n=70,692",
         Model="Decision tree", Features="all 21 survey features",
         Accuracy=0.74, ROC_AUC=np.nan, Sensitivity=0.76, Specificity=0.72),
    dict(Source="Nguyen & Zhang 2025, arXiv:2503.04137 (SAME BRFSS file, 21 features, 80/20 split)",
         Task="Diabetes/prediabetes", Data="BRFSS 2015 balanced, n=70,692",
         Model="KNN (k=75)", Features="all 21 survey features",
         Accuracy=0.72, ROC_AUC=np.nan, Sensitivity=0.74, Specificity=0.68),
    dict(Source="Xu et al. 2023, Diabetes Metab Syndr Obes 16:2141-2151 (doi:10.2147/DMSO.S413829)",
         Task="Metabolic syndrome", Data="Chinese health checkups, n=9,171 (external 2019 set)",
         Model="Naive Bayes", Features="sex, age, BMI, SBP, DBP (non-invasive)",
         Accuracy=0.923, ROC_AUC=0.976, Sensitivity=0.9832, Specificity=0.9132),
    dict(Source="Li, Wu & Kang 2024, Healthcare 12(24):2527 (doi:10.3390/healthcare12242527)",
         Task="Metabolic syndrome", Data="CHARLS cohort (n=6,155)",
         Model="MLP", Features="non-invasive risk factors",
         Accuracy=np.nan, ROC_AUC=0.8908, Sensitivity=np.nan, Specificity=np.nan),
    dict(Source="Li, Wu & Kang 2024, Healthcare 12(24):2527 (doi:10.3390/healthcare12242527)",
         Task="Metabolic syndrome", Data="KNHANES cohort",
         Model="Logistic regression", Features="non-invasive risk factors",
         Accuracy=np.nan, ROC_AUC=0.9101, Sensitivity=np.nan, Specificity=np.nan),
    dict(Source="Shin, Shim & Oh 2023, PLOS ONE 18(6):e0286635 (doi:10.1371/journal.pone.0286635)",
         Task="Metabolic syndrome", Data="Korean health exam, n=70,370",
         Model="Decision tree", Features="waist, SBP, DBP, sex (non-invasive)",
         Accuracy=np.nan, ROC_AUC=0.889, Sensitivity=0.855, Specificity=0.773),
]


# ---------------------------------------------------------------------------
# 1. GENERIC HELPERS
# ---------------------------------------------------------------------------
def in_notebook():
    try:
        get_ipython()  # noqa: F821
        return True
    except NameError:
        return False


def finish_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    if in_notebook():
        plt.show()
    plt.close()


def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # older scikit-learn
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def to_str_cat(s):
    """Categorical -> string (keeps NaN as NaN) so numeric 0/1 codes and text behave the same."""
    return s.map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)


def build_preprocessor(num_cols, cat_cols):
    parts = []
    if num_cols:
        parts.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                           ("scaler", StandardScaler())]), num_cols))
    if cat_cols:
        parts.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                               ("encoder", make_ohe())]), cat_cols))
    return ColumnTransformer(parts)


def prep_frame(X, cat_cols):
    X = X.copy()
    for c in cat_cols:
        X[c] = to_str_cat(X[c])
    return X


def metrics_from_probs(y_true, prob, thr=0.5):
    y_true = np.asarray(y_true).astype(int)
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    return OrderedDict(
        Accuracy=accuracy_score(y_true, pred),
        Precision=precision_score(y_true, pred, zero_division=0),
        Recall_Sensitivity=sens,
        Specificity=spec,
        F1=f1_score(y_true, pred, zero_division=0),
        ROC_AUC=roc_auc_score(y_true, prob),
        PR_AUC=average_precision_score(y_true, prob),
        Balanced_Acc=balanced_accuracy_score(y_true, pred),
        MCC=matthews_corrcoef(y_true, pred),
        TN=tn, FP=fp, FN=fn, TP=tp,
    )


def bootstrap_auc_ci(y_true, prob, n_boot=1000, seed=SEED):
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(roc_auc_score(y_true[idx], prob[idx]))
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)


# ---------------------------------------------------------------------------
# 2. MODELS  (same hyper-parameters as your notebook)
# ---------------------------------------------------------------------------
class SkWrap:
    def __init__(self, est):
        self.est = est

    def fit(self, X, y, Xv=None, yv=None):
        self.est.fit(X, y)
        return self

    def proba(self, X):
        return self.est.predict_proba(X)[:, 1]


def build_dnn(input_dim):
    return Sequential([Input(shape=(input_dim,)),
                       Dense(64, activation="relu"), Dropout(0.2),
                       Dense(32, activation="relu"), Dropout(0.2),
                       Dense(1, activation="sigmoid")])


def build_lann(input_dim):
    """Lifestyle Attention Neural Network: softmax feature-attention gate -> MLP (as in your notebook)."""
    inputs = Input(shape=(input_dim,))
    attention = Dense(input_dim, activation="softmax", name="feature_attention")(inputs)
    attended = Multiply()([inputs, attention])
    x = Dense(64, activation="relu")(attended)
    x = Dropout(0.2)(x)
    x = Dense(32, activation="relu")(x)
    x = Dropout(0.2)(x)
    out = Dense(1, activation="sigmoid")(x)
    return Model(inputs=inputs, outputs=out, name="Lifestyle_Attention_Neural_Network")


class KerasWrap:
    def __init__(self, builder, epochs=100, batch_size=32):
        self.builder, self.epochs, self.batch_size = builder, epochs, batch_size
        self.model = None
        self.history = None

    def fit(self, X, y, Xv=None, yv=None):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        self.model = self.builder(X.shape[1])
        self.model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
        kw = dict(epochs=self.epochs, batch_size=self.batch_size, callbacks=[es], verbose=0)
        if Xv is not None:
            kw["validation_data"] = (Xv, yv)
        else:
            kw["validation_split"] = 0.15
        self.history = self.model.fit(X, y, **kw)
        return self

    def proba(self, X):
        return self.model.predict(X, verbose=0).ravel()

    def attention(self, X):
        sub = Model(inputs=self.model.input, outputs=self.model.get_layer("feature_attention").output)
        return sub.predict(X, verbose=0).mean(axis=0)


def build_models(n_train, quick=False):
    """Returns an ordered dict name -> factory()."""
    big = n_train > 5000
    batch = 256 if big else 32
    epochs = 15 if quick else (60 if big else 100)
    m = OrderedDict()
    m["Logistic Regression"] = lambda: SkWrap(LogisticRegression(max_iter=1000, random_state=SEED))
    m["Decision Tree"] = lambda: SkWrap(DecisionTreeClassifier(max_depth=5, random_state=SEED))
    m["Random Forest"] = lambda: SkWrap(RandomForestClassifier(n_estimators=200, max_depth=8,
                                                               random_state=SEED, n_jobs=-1))
    if HAS_XGB:
        m["XGBoost"] = lambda: SkWrap(XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                                    subsample=0.8, colsample_bytree=0.8,
                                                    random_state=SEED, eval_metric="logloss"))
    if EXTRA_MODELS:
        k = int(min(75, max(5, n_train // 20)))
        m["HistGradientBoosting"] = lambda: SkWrap(HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, random_state=SEED))
        m["Naive Bayes"] = lambda: SkWrap(GaussianNB())
        m["KNN"] = lambda: SkWrap(KNeighborsClassifier(n_neighbors=k, n_jobs=-1))
    if HAS_TF:
        m["Standard DNN"] = lambda: KerasWrap(build_dnn, epochs, batch)
        m["LANN"] = lambda: KerasWrap(build_lann, epochs, batch)
    return m


# ---------------------------------------------------------------------------
# 3. SPLITS
# ---------------------------------------------------------------------------
def split_70_15_15(y, groups=None, seed=SEED):
    """Stratified 70/15/15 split. If `groups` is given, whole patients stay in one split (no leakage)."""
    y = pd.Series(np.asarray(y), index=np.arange(len(y)))
    if groups is None:
        idx = np.arange(len(y))
        tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
        va, te = train_test_split(tmp, test_size=0.50, stratify=y.iloc[tmp], random_state=seed)
        return tr, va, te
    g = pd.DataFrame({"g": np.asarray(groups), "y": y.values})
    gt = g.drop_duplicates("g")
    g_tr, g_tmp = train_test_split(gt, test_size=0.30, stratify=gt["y"], random_state=seed)
    g_va, g_te = train_test_split(g_tmp, test_size=0.50, stratify=g_tmp["y"], random_state=seed)
    pos = np.arange(len(g))
    return (pos[g["g"].isin(set(g_tr["g"])).values],
            pos[g["g"].isin(set(g_va["g"])).values],
            pos[g["g"].isin(set(g_te["g"])).values])


def split_80_20(y, seed=SEED):
    """80% train+val / 20% test (matches the BRFSS paper's split size). 12.5% of the 80% is used as validation."""
    y = np.asarray(y)
    idx = np.arange(len(y))
    tr_all, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    tr, va = train_test_split(tr_all, test_size=0.125, stratify=y[tr_all], random_state=seed)
    return tr, va, te


# ---------------------------------------------------------------------------
# 4. ONE EXPERIMENT = one dataset, all models, test metrics + CV
# ---------------------------------------------------------------------------
def run_experiment(name, spec, out_dir, quick=False, do_cv=True, do_shap=False):
    t0 = time.time()
    X, y = spec["X"], np.asarray(spec["y"]).astype(int)
    num, cat, groups = spec["num"], spec["cat"], spec.get("groups")
    X = prep_frame(X, cat)
    print("\n" + "=" * 78)
    print(f"EXPERIMENT: {name}   ({spec['desc']})")
    print("=" * 78)
    print(f"rows={len(X)}  positives={int(y.sum())}  negatives={int((1 - y).sum())}")
    print(f"numeric={num}\ncategorical={cat}")

    if spec.get("split") == "80_20" and groups is None:
        tr, va, te = split_80_20(y)
    else:
        tr, va, te = split_70_15_15(y, groups)
    print(f"split -> train {len(tr)} | val {len(va)} | test {len(te)}")
    if groups is not None:
        g = np.asarray(groups)
        print("patient overlap train/val/test:",
              len(set(g[tr]) & set(g[va])), len(set(g[tr]) & set(g[te])), len(set(g[va]) & set(g[te])))

    pre = build_preprocessor(num, cat)
    Xtr = pre.fit_transform(X.iloc[tr])
    Xva, Xte = pre.transform(X.iloc[va]), pre.transform(X.iloc[te])
    ytr, yva, yte = y[tr], y[va], y[te]
    feat_names = list(pre.get_feature_names_out())

    models = build_models(len(tr), quick)
    val_rows, test_rows, probs, cms, fitted = [], [], {}, {}, {}
    for mname, factory in models.items():
        print(f"  training {mname} ...", end=" ", flush=True)
        mdl = factory().fit(Xtr, ytr, Xva, yva)
        fitted[mname] = mdl
        pv, pt = mdl.proba(Xva), mdl.proba(Xte)
        probs[mname] = pt
        mv, mt = metrics_from_probs(yva, pv), metrics_from_probs(yte, pt)
        lo, hi = bootstrap_auc_ci(yte, pt)
        mt["AUC_CI95_low"], mt["AUC_CI95_high"] = lo, hi
        val_rows.append(OrderedDict(Dataset=name, Model=mname, **mv))
        test_rows.append(OrderedDict(Dataset=name, Model=mname, **mt))
        cms[mname] = confusion_matrix(yte, (pt >= 0.5).astype(int), labels=[0, 1])
        print(f"test AUC={mt['ROC_AUC']:.3f}  acc={mt['Accuracy']:.3f}")

    # --- paired bootstrap: is LANN significantly different from each other model? ----------
    if "LANN" in probs:
        rng = np.random.default_rng(SEED)
        idxs = [rng.integers(0, len(yte), len(yte)) for _ in range(500)]
        prow = []
        for mname, p in probs.items():
            if mname == "LANN":
                continue
            d = [roc_auc_score(yte[ix], probs["LANN"][ix]) - roc_auc_score(yte[ix], p[ix])
                 for ix in idxs if len(np.unique(yte[ix])) == 2]
            lo, hi = np.percentile(d, [2.5, 97.5])
            verdict = "LANN better" if lo > 0 else ("LANN worse" if hi < 0 else "no significant difference")
            prow.append(OrderedDict(Dataset=name, Compared_with=mname, AUC_diff_LANN_minus_model=np.mean(d),
                                    CI95_low=lo, CI95_high=hi, Verdict=verdict))
        paired = pd.DataFrame(prow)
        os.makedirs(out_dir, exist_ok=True)
        paired.to_csv(os.path.join(out_dir, f"{name}_lann_vs_others.csv"), index=False)
        print("\nPAIRED BOOTSTRAP (AUC difference, LANN minus model; CI excluding 0 = significant)")
        print(paired.round(4).to_string(index=False))

    val_df, test_df = pd.DataFrame(val_rows), pd.DataFrame(test_rows)
    show = ["Model", "Accuracy", "Precision", "Recall_Sensitivity", "Specificity", "F1",
            "ROC_AUC", "AUC_CI95_low", "AUC_CI95_high", "PR_AUC", "Balanced_Acc", "MCC"]
    print("\nTEST RESULTS")
    print(test_df[show].round(4).to_string(index=False))

    # --- save tables -------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    val_df.to_csv(os.path.join(out_dir, f"{name}_validation.csv"), index=False)
    test_df.to_csv(os.path.join(out_dir, f"{name}_test.csv"), index=False)

    # --- ROC curves --------------------------------------------------------
    plt.figure(figsize=(7.5, 6))
    for mname, p in probs.items():
        fpr, tpr, _ = roc_curve(yte, p)
        plt.plot(fpr, tpr, label=f"{mname} (AUC={roc_auc_score(yte, p):.3f})")
    plt.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"ROC curves - {name} (test set)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    finish_plot(os.path.join(out_dir, f"{name}_roc.png"))

    # --- confusion matrices ------------------------------------------------
    n = len(cms)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (mname, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap="Blues")
        ax.set_title(mname, fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Neg", "Pos"])
        ax.set_yticklabels(["Neg", "Pos"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"Confusion matrices - {name} (test set)")
    finish_plot(os.path.join(out_dir, f"{name}_confusion.png"))

    # --- LANN attention ----------------------------------------------------
    if "LANN" in fitted:
        att = fitted["LANN"].attention(Xte)
        att_df = (pd.DataFrame({"Feature": feat_names, "Mean_Attention": att})
                  .sort_values("Mean_Attention", ascending=False).reset_index(drop=True))
        att_df.to_csv(os.path.join(out_dir, f"{name}_lann_attention.csv"), index=False)
        top = att_df.head(15).iloc[::-1]
        plt.figure(figsize=(7, 0.35 * len(top) + 1.5))
        plt.barh(top["Feature"], top["Mean_Attention"])
        plt.xlabel("Mean attention weight (model emphasis, NOT causal effect)")
        plt.title(f"LANN feature attention - {name}")
        finish_plot(os.path.join(out_dir, f"{name}_lann_attention.png"))

    # --- optional SHAP on logistic regression -------------------------------
    if do_shap and "Logistic Regression" in fitted:
        try:
            import shap
            expl = shap.LinearExplainer(fitted["Logistic Regression"].est, Xtr)
            sv = expl.shap_values(Xte[:2000])
            shap.summary_plot(sv, Xte[:2000], feature_names=feat_names, show=False)
            finish_plot(os.path.join(out_dir, f"{name}_shap_lr.png"))
        except Exception as e:  # noqa: BLE001
            print("  [shap skipped]", e)

    # --- cross-validation --------------------------------------------------
    cv_df = None
    if do_cv and not quick:
        print("\n5-fold stratified cross-validation (whole dataset) ...")
        cv_rows = []
        if groups is not None:
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
            splits = list(splitter.split(X, y, np.asarray(groups)))
        else:
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            splits = list(splitter.split(X, y))
        per_model = {k: [] for k in models}
        for k, (a, b) in enumerate(splits, 1):
            p = build_preprocessor(num, cat)
            Xa, Xb = p.fit_transform(X.iloc[a]), p.transform(X.iloc[b])
            fold_models = build_models(len(a), quick)
            for mname, factory in fold_models.items():
                mdl = factory().fit(Xa, y[a])
                per_model[mname].append(metrics_from_probs(y[b], mdl.proba(Xb)))
        for mname, lst in per_model.items():
            d = pd.DataFrame(lst)
            row = OrderedDict(Dataset=name, Model=mname)
            for c in ["Accuracy", "Precision", "Recall_Sensitivity", "Specificity", "F1", "ROC_AUC"]:
                row[c + "_mean"], row[c + "_sd"] = d[c].mean(), d[c].std()
            cv_rows.append(row)
        cv_df = pd.DataFrame(cv_rows)
        cv_df.to_csv(os.path.join(out_dir, f"{name}_cv5.csv"), index=False)
        pretty = pd.DataFrame({"Model": cv_df["Model"]})
        for c in ["Accuracy", "F1", "ROC_AUC"]:
            pretty[c] = [f"{m:.3f} +/- {s:.3f}" for m, s in zip(cv_df[c + "_mean"], cv_df[c + "_sd"])]
        print(pretty.to_string(index=False))

    print(f"[{name}] done in {time.time() - t0:.0f}s")
    return test_df, cv_df


# ---------------------------------------------------------------------------
# 5. DATA LOADERS
# ---------------------------------------------------------------------------
def _clean_age_sex(df, age_col="age", sex_col="sex"):
    if age_col in df:
        df.loc[(df[age_col] < 18) | (df[age_col] > 100), age_col] = np.nan
    if sex_col in df:
        df[sex_col] = df[sex_col].replace({"F": "Female", "Female": "Female", "M": "Male", "Male": "Male"})
    return df


def _patient_key(df):
    return (df["source_dataset"].astype(str) + "_" + df["source_patient_id"].astype(str)).values


def load_own(csv_path, task):
    df = pd.read_csv(csv_path)
    if task == "diabetes":
        d = df[df["disease_task"] == "diabetes"].copy()
        feats = ["age", "bmi", "sex", "smoking", "sleep_hours", "diet_type", "stress_score",
                 "exercise_frequency"]  # 'alcohol' removed on purpose: it exists in only one source (leakage)
        d = _clean_age_sex(d)
        return dict(X=d[feats], y=d["diabetes_target"].astype(int), groups=_patient_key(d),
                    num=["age", "bmi", "sleep_hours", "stress_score"],
                    cat=["sex", "smoking", "diet_type", "exercise_frequency"],
                    desc="own data, diabetes, lifestyle + age/BMI/sex")
    if task == "pcos":
        d = df[df["pcos_target"].notna()].copy()
        feats = ["age", "bmi", "height_cm", "weight_kg", "waist_hip_ratio", "systolic_bp",
                 "diastolic_bp", "regular_exercise", "fast_food"]
        rng = {"age": (18, 100), "bmi": (10.001, 80), "height_cm": (100, 250), "weight_kg": (20.001, 300),
               "waist_hip_ratio": (0.0001, 2), "systolic_bp": (70, 250), "diastolic_bp": (40, 150)}
        for c in feats:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        for c, (lo, hi) in rng.items():
            d.loc[(d[c] < lo) | (d[c] > hi), c] = np.nan
        for c in ["regular_exercise", "fast_food"]:
            d.loc[~d[c].isin([0, 1]), c] = np.nan
        return dict(X=d[feats], y=d["pcos_target"].astype(int), groups=_patient_key(d),
                    num=feats, cat=[], desc="own data, PCOS, 9 non-invasive features")
    if task == "thyroid":
        d = df[df["thyroid_target"].notna()].copy()
        d = _clean_age_sex(d)
        return dict(X=d[["age", "sex"]], y=d["thyroid_target"].astype(int), groups=_patient_key(d),
                    num=["age"], cat=["sex"], desc="own data, thyroid, age + sex only")
    raise ValueError(task)


BRFSS_AGE_YEARS = {1: 21, 2: 27, 3: 32, 4: 37, 5: 42, 6: 47, 7: 52, 8: 57, 9: 62, 10: 67,
                   11: 72, 12: 77, 13: 82}  # BRFSS 5-year age bands -> band mid-point


def load_brfss(csv_path, sample=None, all_features=False):
    d = pd.read_csv(csv_path)
    if sample and sample < len(d):
        d = d.sample(sample, random_state=SEED)
    d = d.copy()
    if all_features:
        # Same 21 predictors as Nguyen & Zhang 2025 (arXiv:2503.04137), no blood tests. 80/20 split like that paper.
        feats = [c for c in d.columns if c != "Diabetes_binary"]
        return dict(X=d[feats], y=d["Diabetes_binary"].astype(int), groups=None, num=feats, cat=[],
                    split="80_20",
                    desc="BRFSS 2015, ALL 21 survey features, 80/20 split (comparable with Nguyen & Zhang 2025)")
    d["Age_years"] = d["Age"].map(BRFSS_AGE_YEARS)
    # Only lifestyle / demographic / anthropometric columns (no HighBP, HighChol, GenHlth ... = not lifestyle)
    num = ["Age_years", "BMI", "MentHlth"]          # MentHlth = bad-mental-health days in last 30 (stress proxy)
    cat = ["Sex", "Smoker", "HvyAlcoholConsump", "PhysActivity", "Fruits", "Veggies"]
    return dict(X=d[num + cat], y=d["Diabetes_binary"].astype(int), groups=None, num=num, cat=cat,
                desc="BRFSS 2015 (CDC), diabetes/prediabetes vs none, lifestyle features")


def load_uci(csv_path, drop_cardinal=False):
    d = pd.read_csv(csv_path)
    d.columns = [c.strip().lower().replace(" ", "_") for c in d.columns]
    yes_no = [c for c in d.columns if c not in ("age", "gender", "class")]
    for c in yes_no:
        d[c] = d[c].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0})
    d["class"] = d["class"].astype(str).str.strip().str.lower().map({"positive": 1, "negative": 0, "1": 1, "0": 0})
    d["gender"] = d["gender"].astype(str).str.strip().str.capitalize()
    if drop_cardinal:
        yes_no = [c for c in yes_no if c not in ("polyuria", "polydipsia")]
    feats = ["age", "gender"] + yes_no
    return dict(X=d[feats], y=d["class"].astype(int), groups=None,
                num=["age"] + yes_no, cat=["gender"],
                desc="UCI Early Stage Diabetes Risk (symptom questionnaire)"
                     + (" WITHOUT polyuria/polydipsia" if drop_cardinal else ""))


# ---------------------------------------------------------------------------
# 6. PAPER COMPARISON
# ---------------------------------------------------------------------------
def build_comparison(all_test, all_cv, out_dir):
    rows = []
    for p in PAPERS:
        rows.append(OrderedDict(Source=p["Source"], Task=p["Task"], Data=p["Data"], Model=p["Model"],
                                Features=p["Features"], Accuracy=p["Accuracy"], ROC_AUC=p["ROC_AUC"],
                                Sensitivity=p["Sensitivity"], Specificity=p["Specificity"]))
    for _, r in all_test.iterrows():
        if r["Model"] not in ("LANN",) and r["Model"] != all_test[all_test["Dataset"] == r["Dataset"]] \
                .sort_values("ROC_AUC", ascending=False).iloc[0]["Model"]:
            continue  # keep only LANN and the best-AUC model of each dataset
        rows.append(OrderedDict(Source="THIS WORK (test split)", Task=r["Dataset"], Data=r["Dataset"],
                                Model=r["Model"], Features="see experiment table",
                                Accuracy=r["Accuracy"], ROC_AUC=r["ROC_AUC"],
                                Sensitivity=r["Recall_Sensitivity"], Specificity=r["Specificity"]))
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(out_dir, "paper_comparison.csv"), index=False)

    # AUC bar chart: papers vs this work (best model per dataset, LANN)
    plot_rows = [(f"{p['Model']}\n({p['Source'].split(',')[0]}, {p['Data'].split(',')[0][:18]})", p["ROC_AUC"],
                  "paper") for p in PAPERS]
    for ds, g in all_test.groupby("Dataset"):
        plot_rows.append((f"LANN\n{ds}", g[g["Model"] == "LANN"]["ROC_AUC"].max() if (g["Model"] == "LANN").any()
                          else np.nan, "ours"))
        best = g.sort_values("ROC_AUC", ascending=False).iloc[0]
        plot_rows.append((f"{best['Model']}\n{ds}", best["ROC_AUC"], "ours"))
    pdf = pd.DataFrame(plot_rows, columns=["label", "auc", "kind"]).dropna()
    plt.figure(figsize=(max(9, 0.7 * len(pdf)), 6))
    colors = ["tab:orange" if k == "paper" else "tab:blue" for k in pdf["kind"]]
    plt.bar(range(len(pdf)), pdf["auc"], color=colors)
    plt.xticks(range(len(pdf)), pdf["label"], rotation=75, ha="right", fontsize=7)
    plt.axhline(0.5, ls="--", color="grey")
    plt.ylim(0.4, 1.0)
    plt.ylabel("ROC-AUC")
    plt.title("ROC-AUC: published papers (orange) vs this work (blue)\n"
              "NOTE: papers predict metabolic syndrome; this work predicts diabetes/PCOS/thyroid")
    finish_plot(os.path.join(out_dir, "paper_comparison_auc.png"))
    # accuracy chart (only rows that report accuracy; includes the same-dataset BRFSS paper)
    acc = [(f"{r['Model']}\n{str(r['Source']).split(',')[0][:22]}", r["Accuracy"],
            "paper" if not str(r["Source"]).startswith("THIS") else "ours")
           for _, r in comp.iterrows() if pd.notna(r["Accuracy"])]
    if acc:
        adf = pd.DataFrame(acc, columns=["label", "acc", "kind"])
        plt.figure(figsize=(max(9, 0.6 * len(adf)), 6))
        plt.bar(range(len(adf)), adf["acc"], color=["tab:orange" if k == "paper" else "tab:blue" for k in adf["kind"]])
        plt.xticks(range(len(adf)), adf["label"], rotation=75, ha="right", fontsize=7)
        plt.ylim(0.4, 1.0)
        plt.ylabel("Accuracy")
        plt.title("Accuracy: published papers (orange) vs this work (blue)")
        finish_plot(os.path.join(out_dir, "paper_comparison_accuracy.png"))
    return comp


# ---------------------------------------------------------------------------
# 7. MAIN
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own-csv", default=DEFAULTS["own_csv"])
    ap.add_argument("--brfss-csv", default=DEFAULTS["brfss_csv"])
    ap.add_argument("--uci-csv", default=DEFAULTS["uci_csv"])
    ap.add_argument("--out-dir", default=DEFAULTS["out_dir"])
    ap.add_argument("--quick", action="store_true", help="few epochs, no cross-validation")
    ap.add_argument("--no-cv", action="store_true")
    ap.add_argument("--shap", action="store_true")
    ap.add_argument("--brfss-sample", type=int, default=None, help="subsample BRFSS rows for speed")
    ap.add_argument("--skip-own", action="store_true")
    ap.add_argument("--extra-models", action="store_true", help="add HistGradientBoosting, Naive Bayes, KNN")
    ap.add_argument("--brfss-all", action="store_true", help="also run BRFSS with all 21 features + 80/20 split (paper-comparable)")
    ap.add_argument("--skip-external", action="store_true")
    args, _ = ap.parse_known_args()

    global EXTRA_MODELS
    EXTRA_MODELS = args.extra_models
    os.makedirs(args.out_dir, exist_ok=True)
    jobs = []
    if not args.skip_own:
        ok_own = os.path.exists(args.own_csv)
        if ok_own:
            cols = list(pd.read_csv(args.own_csv, nrows=1).columns)
            if "disease_task" not in cols:
                print(f"[skip] {args.own_csv} is NOT your multi-disease dataset (columns: {cols[:8]})")
                ok_own = False
        if ok_own:
            for t in ["diabetes", "pcos", "thyroid"]:
                jobs.append((f"own_{t}", lambda t=t: load_own(args.own_csv, t)))
        elif not os.path.exists(args.own_csv):
            print(f"[skip] your CSV not found: {args.own_csv}")
    if not args.skip_external:
        if os.path.exists(args.brfss_csv):
            jobs.append(("ext1_brfss_diabetes", lambda: load_brfss(args.brfss_csv, args.brfss_sample)))
            if args.brfss_all:
                jobs.append(("ext1b_brfss_all21_paper_split",
                             lambda: load_brfss(args.brfss_csv, args.brfss_sample, all_features=True)))
        else:
            print(f"[skip] BRFSS file not found: {args.brfss_csv}")
        if os.path.exists(args.uci_csv):
            jobs.append(("ext2_uci_early_diabetes", lambda: load_uci(args.uci_csv)))
            jobs.append(("ext2b_uci_no_polyuria_polydipsia", lambda: load_uci(args.uci_csv, True)))
        else:
            print(f"[skip] UCI file not found: {args.uci_csv}")
    if not jobs:
        sys.exit("No datasets found. Put the CSV files next to this script (see the dataset links).")

    tests, cvs = [], []
    for name, loader in jobs:
        try:
            spec = loader()
            t, c = run_experiment(name, spec, args.out_dir, quick=args.quick,
                                  do_cv=not args.no_cv, do_shap=args.shap)
            tests.append(t)
            if c is not None:
                cvs.append(c)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"[ERROR] experiment {name} failed: {e}")

    if not tests:
        sys.exit("All experiments failed.")
    all_test = pd.concat(tests, ignore_index=True)
    all_test.to_csv(os.path.join(args.out_dir, "ALL_test_results.csv"), index=False)
    all_cv = pd.concat(cvs, ignore_index=True) if cvs else pd.DataFrame()
    if len(all_cv):
        all_cv.to_csv(os.path.join(args.out_dir, "ALL_cv5_results.csv"), index=False)

    comp = build_comparison(all_test, all_cv, args.out_dir)

    print("\n" + "#" * 78)
    print("FINAL SUMMARY (test split, threshold 0.5)")
    print("#" * 78)
    cols = ["Dataset", "Model", "Accuracy", "Precision", "Recall_Sensitivity", "Specificity",
            "F1", "ROC_AUC", "AUC_CI95_low", "AUC_CI95_high"]
    print(all_test[cols].round(4).to_string(index=False))
    print("\nPAPER COMPARISON")
    print(comp[["Source", "Task", "Model", "Accuracy", "ROC_AUC", "Sensitivity", "Specificity"]]
          .round(4).to_string(index=False))
    print(f"\nAll tables and figures saved in: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
