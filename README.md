# Does Correcting Class Imbalance Compromise Explainability?

A comparative study of SHAP and LIME rank stability across Random Forest, XGBoost, and TabNet for credit risk prediction on the Give Me Some Credit (GMSC) dataset.

Six class-imbalance correction techniques (No Balancing, SMOTE, ADASYN, Tomek Links, SMOTE-Tomek, Class Weight) are applied to each of three models, and Sequential Rank Agreement (SRA) — a bounded-Jaccard approximation computed over bootstrap re-fits — is used to measure how stable SHAP and LIME feature-importance rankings stay under each correction technique.

## Repository structure

```
.
├── notebooks/
│   ├── Code_GMSC_RF_Analysis.ipynb      # Random Forest: tuning, bootstrap SRA, plots
│   └── TabNet_6Technique_Rerun.ipynb    # TabNet: tuning, bootstrap SRA, plots (Colab-ready)
├── scripts/
│   └── brief2_xgboost.py                # XGBoost: tuning, bootstrap SRA, plots
├── data/
│   ├── GMC_train_final.csv              # Preprocessed GMSC training split (15 features + target)
│   └── GMC_test_final.csv               # Preprocessed GMSC test split
├── results/
│   ├── results_rf.csv                   # Random Forest performance + SRA, per technique
│   ├── run_log_rf.csv                   # Random Forest run log (bootstrap counts, timing)
│   └── TabNet_results.csv               # TabNet performance + SRA, per technique
├── assets/figures/                      # All charts referenced in the report (ROC, SRA bars, SRA-vs-depth)
├── report/
│   ├── report.tex                       # Full report source (LaTeX / Overleaf-ready)
│   └── GMSC_Credit_Risk_Explainability_Report.pdf
├── requirements.txt
└── .gitignore
```

## Models and techniques

| Model | Explainer (SHAP) | Bootstrap repetitions |
|---|---|---|
| Random Forest | `TreeExplainer` (exact) | 5, all 6 techniques |
| XGBoost | `TreeExplainer` (exact) | 8, all 6 techniques |
| TabNet | `KernelExplainer` (approximate) | 5, all 6 techniques |

## Key result

- **Random Forest + ADASYN**: F1 = 0.430, SHAP SRA = 0.971 — best joint performance/stability.
- **XGBoost + Class Weight**: Recall = 0.783, SHAP SRA = 0.870 — recommended for deployment.
- **TabNet**: SHAP SRA never exceeds 0.588 in any configuration — explanation instability here is architectural (driven by the `KernelExplainer` approximation), not technique-driven.

Full methodology, results tables, and figures are in `report/GMSC_Credit_Risk_Explainability_Report.pdf`.

## Important disclosure

The Sequential Rank Agreement (SRA) implementation used throughout this project is a **pairwise bounded-Jaccard approximation**, not the original rank-variance statistic of Ekstrøm, Gerds & Jensen (2019). Scores are internally consistent across all models/techniques in this repository but are **not** numerically comparable to SRA values reported elsewhere using the original formulation. See the report's Methodology section for full details.

## Reproducing

```bash
pip install -r requirements.txt
```

Then run the notebooks in `notebooks/` (Random Forest, TabNet — the TabNet notebook is designed for Google Colab with a GPU runtime) and the script in `scripts/` (XGBoost) against the data in `data/`. Each produces its own results CSV and figure set, matching what's already in `results/` and `assets/figures/`.

## Authors

Bantu Charu Haasini (GMRIT, Rajam) · Amish Prasad (IGIDR, Mumbai) · Aheli Debnath (St. Xavier's College (Autonomous), Kolkata) · Kommineni Harshini (SRMIST, Trichy) · Sangita Vitthalrao Dubukwad (DSE, Delhi)

Project Guide / Mentor: Rithesh Sreenivasan
Submitted to: IDEAS — Institute of Data Engineering, Analytics and Science Foundation, ISI Kolkata
