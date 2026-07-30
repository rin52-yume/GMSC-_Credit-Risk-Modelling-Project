"""
BRIEF 2 — XGBoost
6 imbalance-correction techniques x {tune -> fit w/ early stopping -> evaluate -> SHAP -> LIME -> bootstrap SRA}

Key XGBoost-specific point handled here: the early-stopping validation slice is
ALWAYS a stratified RANDOM split (train_test_split(..., stratify=y, shuffle=True)),
never a positional tail slice -- SMOTE/ADASYN/SMOTE-Tomek append synthetic rows
to the end of the array, so a tail slice would be biased toward fabricated data.
This applies to the final fit AND to every one of the 8 bootstrap reps.

Run:
    python brief2_xgboost.py
Expects GMC_train_final.csv and GMC_test_final.csv in the same folder.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score, matthews_corrcoef,
    roc_auc_score, average_precision_score, roc_curve,
)
from imblearn.pipeline import Pipeline as ImbPipeline

import shap
from lime.lime_tabular import LimeTabularExplainer

from data_utils import load_data
from sra_utils import TECHNIQUES, get_resampler, rank_from_importance, jaccard_sra_by_depth

# ---------------------------------------------------------------------------
TRAIN_PATH = "GMC_train_final.csv"
TEST_PATH = "GMC_test_final.csv"
RANDOM_STATE = 42
N_OPTUNA_TRIALS = 25
N_CV_FOLDS = 3
N_BOOTSTRAP = 8
LIME_SAMPLE_SIZE = 80
EARLY_STOPPING_ROUNDS = 20
VALIDATION_FRACTION = 0.15   # internal carve for early stopping, taken from the corrected train set
OUTPUT_PREFIX = "xgb"
# ---------------------------------------------------------------------------


def make_xgb(params, scale_pos_weight=1.0, early_stopping_rounds=None):
    kwargs = dict(
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        n_estimators=params["n_estimators"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        reg_alpha=params["reg_alpha"],
        reg_lambda=params["reg_lambda"],
        min_child_weight=params["min_child_weight"],
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        eval_metric="auc",
        use_label_encoder=False,
        n_jobs=-1,
    )
    if early_stopping_rounds is not None:
        kwargs["early_stopping_rounds"] = early_stopping_rounds
    return XGBClassifier(**kwargs)


def scale_pos_weight_for(technique, y):
    if technique == "Class Weight":
        neg, pos = np.bincount(y)
        return neg / pos
    return 1.0


def build_cv_pipeline(technique, params, y_train_for_spw):
    resampler = get_resampler(technique, RANDOM_STATE)
    spw = scale_pos_weight_for(technique, y_train_for_spw)
    clf = make_xgb(params, scale_pos_weight=spw, early_stopping_rounds=None)  # no early stop during CV tuning
    if resampler is None:
        return ImbPipeline([("clf", clf)])
    return ImbPipeline([("resampler", resampler), ("clf", clf)])


def optuna_objective(trial, technique, X_train, y_train):
    params = {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
    }
    pipe = build_cv_pipeline(technique, params, y_train)
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
    return scores.mean()


def tune_technique(technique, X_train, y_train):
    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(lambda t: optuna_objective(t, technique, X_train, y_train),
                   n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    return study.best_params


def apply_technique_once(technique, X_train, y_train):
    resampler = get_resampler(technique, RANDOM_STATE)
    if resampler is None:
        return X_train.copy(), y_train.copy()
    X_res, y_res = resampler.fit_resample(X_train, y_train)
    return pd.DataFrame(X_res, columns=X_train.columns), pd.Series(y_res)


def random_validation_split(X, y, val_fraction, random_state):
    """Stratified RANDOM split -- never a positional tail slice (see module docstring)."""
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=val_fraction, stratify=y, shuffle=True, random_state=random_state
    )
    return X_fit, X_val, y_fit, y_val


def fit_final_model(technique, best_params, X_train_corrected, y_train_corrected, seed):
    spw = scale_pos_weight_for(technique, y_train_corrected)
    X_fit, X_val, y_fit, y_val = random_validation_split(
        X_train_corrected, y_train_corrected, VALIDATION_FRACTION, seed
    )
    model = make_xgb(best_params, scale_pos_weight=spw,
                      early_stopping_rounds=EARLY_STOPPING_ROUNDS)
    model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    return model


def evaluate(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)
    return {
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "mcc": matthews_corrcoef(y_test, preds),
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
    }, proba


def shap_ranking(model, X):
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        sv = sv[:, :, 1]
    mean_abs_shap = np.abs(sv).mean(axis=0)
    return rank_from_importance(mean_abs_shap, list(X.columns))


def lime_ranking(model, X_train_corrected, X_test, sample_size, rng):
    explainer = LimeTabularExplainer(
        training_data=X_train_corrected.values,
        feature_names=list(X_train_corrected.columns),
        class_names=["0", "1"],
        mode="classification",
        discretize_continuous=True,
        random_state=RANDOM_STATE,
    )
    idx = rng.choice(len(X_test), size=min(sample_size, len(X_test)), replace=False)
    n_features = X_test.shape[1]
    importance_accum = np.zeros(n_features)
    feature_names = list(X_test.columns)
    for i in idx:
        exp = explainer.explain_instance(
            X_test.values[i], model.predict_proba, num_features=n_features
        )
        local = dict(exp.as_list())
        row_importance = np.zeros(n_features)
        for cond_str, weight in local.items():
            for j, fname in enumerate(feature_names):
                if fname in cond_str:
                    row_importance[j] += abs(weight)
                    break
        importance_accum += row_importance
    mean_abs_lime = importance_accum / len(idx)
    return rank_from_importance(mean_abs_lime, feature_names)


def bootstrap_sra(technique, best_params, X_train_corrected, y_train_corrected, X_test, rng):
    shap_rankings = []
    lime_rankings = []
    n = len(X_train_corrected)
    for b in range(N_BOOTSTRAP):
        boot_idx = rng.integers(0, n, size=n)
        Xb = X_train_corrected.iloc[boot_idx].reset_index(drop=True)
        yb = y_train_corrected.iloc[boot_idx].reset_index(drop=True)

        # fresh, random, stratified early-stopping slice for THIS bootstrap rep
        seed_b = int(rng.integers(0, 1_000_000))
        model_b = fit_final_model(technique, best_params, Xb, yb, seed=seed_b)

        shap_rankings.append(shap_ranking(model_b, X_test))
        lime_rankings.append(
            lime_ranking(model_b, Xb, X_test, LIME_SAMPLE_SIZE, rng)
        )

    sra_shap_mean, sra_shap_depth = jaccard_sra_by_depth(shap_rankings)
    sra_lime_mean, sra_lime_depth = jaccard_sra_by_depth(lime_rankings)
    return sra_shap_mean, sra_shap_depth, sra_lime_mean, sra_lime_depth


def main():
    print("Loading data...")
    X_train, y_train, X_test, y_test, _ = load_data(TRAIN_PATH, TEST_PATH)
    rng = np.random.default_rng(RANDOM_STATE)

    results = []
    roc_curves = {}
    sra_shap_depth_curves = {}
    sra_lime_depth_curves = {}

    for technique in TECHNIQUES:
        print(f"\n=== {technique} ===")

        print("  Tuning (Optuna, leakage-safe CV, no early stopping during search)...")
        best_params = tune_technique(technique, X_train, y_train)
        print(f"  Best params: {best_params}")

        print("  Applying technique to full training set + fitting final model (random val split for early stop)...")
        X_train_corr, y_train_corr = apply_technique_once(technique, X_train, y_train)
        model = fit_final_model(technique, best_params, X_train_corr, y_train_corr, seed=RANDOM_STATE)

        print("  Evaluating on test set...")
        metrics, proba = evaluate(model, X_test, y_test)
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_curves[technique] = (fpr, tpr, metrics["roc_auc"])

        print("  SHAP (full test set)...")
        _ = shap_ranking(model, X_test)

        print(f"  Bootstrap SRA ({N_BOOTSTRAP} reps, each with its own random early-stop split)...")
        sra_shap_mean, sra_shap_depth, sra_lime_mean, sra_lime_depth = bootstrap_sra(
            technique, best_params, X_train_corr, y_train_corr, X_test, rng
        )
        sra_shap_depth_curves[technique] = sra_shap_depth
        sra_lime_depth_curves[technique] = sra_lime_depth

        row = {"technique": technique, **metrics,
               "sra_shap": sra_shap_mean, "sra_lime": sra_lime_mean}
        results.append(row)
        print(f"  -> ROC-AUC={metrics['roc_auc']:.4f}  SRA_SHAP={sra_shap_mean:.4f}  SRA_LIME={sra_lime_mean:.4f}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{OUTPUT_PREFIX}_results.csv", index=False)
    print("\nSaved results table ->", f"{OUTPUT_PREFIX}_results.csv")
    print(results_df)

    plt.figure(figsize=(7, 6))
    for technique, (fpr, tpr, auc) in roc_curves.items():
        plt.plot(fpr, tpr, label=f"{technique} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("XGBoost — ROC Curves by Imbalance Technique")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_PREFIX}_roc_overlay.png", dpi=150)
    plt.close()

    for metric_name, col in [("SHAP", "sra_shap"), ("LIME", "sra_lime")]:
        plt.figure(figsize=(7, 5))
        plt.bar(results_df["technique"], results_df[col])
        plt.ylabel(f"SRA ({metric_name}) — bounded Jaccard approximation")
        plt.title(f"XGBoost — SRA ({metric_name}) by Technique")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_PREFIX}_sra_{metric_name.lower()}_bar.png", dpi=150)
        plt.close()

    for metric_name, depth_curves in [("SHAP", sra_shap_depth_curves), ("LIME", sra_lime_depth_curves)]:
        plt.figure(figsize=(8, 6))
        for technique, depth_dict in depth_curves.items():
            depths = sorted(depth_dict.keys())
            vals = [depth_dict[d] for d in depths]
            plt.plot(depths, vals, marker="o", markersize=3, label=technique)
        plt.xlabel("Feature-rank depth (top-d)")
        plt.ylabel(f"SRA ({metric_name}) at depth d")
        plt.title(f"XGBoost — SRA-vs-Depth ({metric_name})")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_PREFIX}_sra_{metric_name.lower()}_vs_depth.png", dpi=150)
        plt.close()

    print("\nAll graphs saved with prefix:", OUTPUT_PREFIX)


if __name__ == "__main__":
    main()
