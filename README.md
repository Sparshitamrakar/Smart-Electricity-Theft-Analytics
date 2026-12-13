# Smart Electricity Theft Analytics

Machine learning pipeline and interactive Streamlit dashboard for detecting non-technical losses (electricity theft) in smart meter consumption data, built with CatBoost and SHAP explainability.

**Live Dashboard:** (https://smart-electricity-theft-analytics-c4z8fkpux9uhmnadeccvh9.streamlit.app/)

---

## Overview

Non-technical losses—such as meter bypassing, tampering, and unauthorized tapping—account for significant revenue loss in power distribution grids. Detecting these anomalies from smart meter time-series data requires handling severe class imbalance, missing intervals, and providing interpretable evidence so field engineers can prioritize physical inspections.

This project implements an end-to-end detection and auditing workflow across four stages:

1. **Time-Series Feature Engineering (`features.py`)**  
   Extracts 34 domain-specific behavioral and statistical features from daily smart meter readings, capturing sudden consumption drops, rolling variance, load asymmetry, zero-usage streaks, and seasonal deviations.

2. **Model Training & Ablation Analysis (`02_train_evaluate.ipynb`)**  
   Trains and evaluates CatBoost alongside an ensemble baseline (`ensemble_theft_model.pkl`) on the State Grid Corporation of China (SGCC) smart meter dataset. Includes comparative model benchmarks (`table1_model_benchmark`) and feature ablation experiments (`table2_ablation_study`).

3. **Cross-Dataset Evaluation (`03_cross_dataset_london.ipynb`)**  
   Tests model transferability on an independent London Smart Meter dataset (`table3_cross_dataset_london`) to evaluate generalization across different consumption distributions.

4. **Consumer Audit & SHAP Diagnostics (`04_audit_pipeline.ipynb`)**  
   Produces ranked consumer risk reports (`datasetsmall_audit_report`) paired with meter-level SHAP explanation plots so individual flags can be traced back to specific consumption anomalies.

---

## Dashboard Features (`app.py`)

* **Precomputed & Calibrated Scoring:** Uses calibrated decision thresholds (`model_metadata.json`) and precomputed evaluation caches (`sgcc_precomputed.pkl`) for fast interactive exploration.
* **Global & Meter-Level SHAP Explanations:** Displays dataset-wide feature drivers as well as local SHAP breakdowns for individual flagged consumers.
* **Custom CSV Auditing:** Supports uploading new smart meter consumption files, running the 34-feature extraction pipeline automatically, and exporting scored audit results.
* **Evaluation Artifacts:** Displays ROC-AUC comparisons, global SHAP summary plots, and cross-dataset validation metrics generated during training.

---

## Repository Structure

```text
Smart-Electricity-Theft-Analytics/
├── app.py                                 # Streamlit web application
├── features.py                            # 34-feature engineering pipeline
├── requirements.txt                       # Python dependencies
├── 02_train_evaluate.ipynb                # Training, benchmarking, and ablation study
├── 03_cross_dataset_london.ipynb          # Cross-dataset validation on London smart meters
├── 04_audit_pipeline.ipynb                # Consumer audit report and SHAP plot generation
└── artifacts/
    ├── catboost_theft_model.pkl           # Trained CatBoost classifier
    ├── ensemble_theft_model.pkl           # Trained ensemble benchmark model
    ├── model_metadata.json                # Feature list and calibrated classification threshold
    ├── sgcc_precomputed.pkl               # Precomputed SGCC results for low-latency UI
    ├── datasetsmall_audit_report.*        # Generated consumer risk audit table
    ├── audit_shap_*.png                   # Meter-level SHAP diagnostic figures
    ├── fig1_roc_curves_300dpi.png         # ROC-AUC comparison curve
    ├── fig2_global_shap_300dpi.png        # Global SHAP feature importance plot
    ├── fig3_london_cross_dataset_300dpi.png # Cross-dataset validation figure
    └── table1–3 & metrics_summary         # Benchmark, ablation, and summary tables

Bash------
git clone [https://github.com/Sparshitamrakar/Smart-Electricity-Theft-Analytics.git](https://github.com/Sparshitamrakar/Smart-Electricity-Theft-Analytics.git)
cd Smart-Electricity-Theft-Analytics
pip install -r requirements.txt
streamlit run app.py
