# Smart Electricity Theft Analytics

An end-to-end machine learning dashboard for detecting non-technical losses (electricity theft) in smart meter consumption data using **CatBoost** and **SHAP** explainability.

**[Launch Live Interactive Dashboard](https://smart-electricity-theft-analytics-c4z8fkpux9uhmnadeccvh9.streamlit.app/)**

---

## Key Features
* **Automated Theft Detection:** Trained CatBoost classifier with engineered time-series consumption features (`features.py`) and precomputed evaluation caches for fast inference.
* **SHAP Explainability:** Inspect both global feature importance and individual smart meter SHAP explanations to understand why a consumer is flagged.
* **Cross-Dataset Generalization:** Includes evaluation benchmarks and cross-dataset validation workflows across smart meter datasets.

## Repository Structure
* `app.py` — Main Streamlit web application and interactive dashboard UI.
* `features.py` — Domain-specific feature engineering pipeline for smart meter time-series data.
* `artifacts/` — Trained model (`catboost_theft_model.pkl`), feature metadata (`model_metadata.json`), precomputed dashboard cache (`sgcc_precomputed.pkl`), and 300-DPI evaluation figures.
* `02_train_evaluate.ipynb` – `04_audit_pipeline.ipynb` — Model training, cross-dataset evaluation, and audit notebooks.
* `requirements.txt` — Python dependencies for cloud deployment.
