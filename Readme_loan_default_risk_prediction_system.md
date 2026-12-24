# Loan Default Risk Prediction System

**Business Client:** Alpha Dreamers Banking Consortium  
**Student Name:** Edwin Phillip  
**Role:** Junior BI / Data Science Technician  
**Project Type:** Capstone Project 01 — Supervised Machine Learning (Binary Classification) & End-to-End Deployment  
**Live App:** [Loan Default Risk Prediction System (Streamlit)](https://loan-default-prediction-system-app-qxh69mv8cduxwuktnb9swt.streamlit.app/)

---

## 1. Problem Statement
Alpha Dreamers Banking Consortium provides lending, savings, and transaction services to individuals and businesses. Following an annual board review that raised concerns about elevated personal-loan default rates and inconsistent manual risk screening, the Business Intelligence team was commissioned to investigate historical repayment outcomes and build an explainable **decision-support prototype** for loan officers.

The system estimates the probability of default (`Risk_Flag`: `0` = no recorded default, `1` = recorded default) and flags applicants for closer manual inspection. It is strictly a **human-in-the-loop** triage tool—never an automated approve/decline engine.

---

## 2. Project Objectives
1. Audit and explore historical applicant data to uncover default-risk patterns across tenure, housing, demographics, and geography without treating association as causation.
2. Build a reproducible, leakage-free scikit-learn `Pipeline` / `ColumnTransformer` fitted strictly on training data.
3. Engineer pre-outcome domain features and benchmark them against a raw-feature baseline.
4. Train, evaluate, and persist an interpretable **Logistic Regression** binary classifier, analyzing threshold trade-offs between false positives (review burden) and false negatives (missed defaults).
5. Deploy an interactive **Streamlit** web application with input validation, error handling, probability output, and explanatory risk categories.
6. Communicate findings, operational recommendations, and limitations in a two-page executive BI report.

---

## 3. Dataset Description & Source
* **Working Dataset:** `CSE bank data project 1.csv` (course-provided dataset; external collection period and `Income` currency/period are undocumented in the source file).
* **Size:** **252,000 rows × 13 columns** (0 missing values, 0 duplicate rows, strictly unique `Id`).
* **Target Variable (`Risk_Flag`):** Binary observed outcome — `0` = no recorded default (**221,004 / 87.70%**), `1` = recorded default (**30,996 / 12.30%**).
* **Features (11 predictors after dropping `Id` and `Risk_Flag`):**
  * **Numeric (5):** `Income` (10,310–9,999,938), `Age` (21–79), `Experience` (0–20), `CURRENT_JOB_YRS` (0–14), `CURRENT_HOUSE_YRS` (10–14).
  * **Categorical (6):** `Married/Single`, `House_Ownership`, `Car_Ownership`, `Profession` (51 unique), `STATE` (28 unique), `CITY` (316 unique, cleaned of bracketed noise such as `Kota[6]`).
* **Data Quality Note:** 32,189 records (**12.77%**) have an implied career-start age (`Age − Experience`) below 18 and are flagged as a data-integrity limitation.
* *Note:* The capstone brief also references the UCI *Default of Credit Card Clients* dataset (ID: 350) as an approved benchmark source; this repository implements the full pipeline on the provided `CSE bank data project 1.csv` file.

---

## 4. Project Methodology
The project follows a structured nine-phase workflow:
1. **Business Understanding & Problem Framing** — Defined users, binary target, error costs (FP vs. FN), exploratory questions, and data dictionary.
2. **Data Loading, Inspection & Quality Audit** — Verified schema, types, nulls, duplicates, IQR outliers, cardinalities, class imbalance, and suspicious `Age − Experience < 18` records.
3. **Exploratory Data Analysis & Visualization** — Produced **12 purposeful Matplotlib/Seaborn charts** covering target balance, tenure spreads, state/profession concentrations, and default rates across income, housing, car ownership, marital status, age, experience, job years, and house years.
4. **Leakage-Free Data Preparation** — Dropped `Id`, `Risk_Flag`, and temporary EDA band columns; applied a stratified **80/20 train/test split** (`random_state=42`, preserving 12.3% default rate in both folds); fitted preprocessing inside a `ColumnTransformer` on training data only (`SimpleImputer` + `StandardScaler` for numerics; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categoricals).
5. **Feature Engineering & Baseline Comparison** — Created four pre-outcome ratios (`job_stability_ratio`, `income_per_exp_yr`, `career_start_age`, `house_tenure_ratio`), verified zero leakage/infinities, and compared against the raw-feature baseline.
6. **Classification Modelling & Pipeline Persistence** — Trained unweighted and `class_weight="balanced"` Logistic Regression (`max_iter=1000`, `random_state=42`); inspected top coefficients; saved the full fitted pipeline to `model/alpha_dreamers_lr_pipeline.joblib` via `joblib`.
7. **Model Evaluation & Metrics** — Benchmarked against an all-0 dummy classifier (`87.70%` accuracy trap), evaluated ROC-AUC, PR-AUC, confusion matrix, precision/recall/F1, and threshold trade-offs (`0.50` down to `0.30`).
8. **Interactive Streamlit App & Deployment** — Built `app.py` loading the identical serialized pipeline, added validation/consistency warnings, and deployed to Streamlit Community Cloud.
9. **Executive BI Reporting** — Synthesized findings, metrics, recommendations, and governance notes into a two-page report (`report/`).

---

## 5. Tools & Technologies Used
* **Language:** Python 3
* **Data Manipulation & Analysis:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning & Persistence:** `scikit-learn` (`1.6.1`), `joblib`
* **Web App & Deployment:** `streamlit`, Streamlit Community Cloud
* **Version Control & Environment:** Git, GitHub, Google Colab / Jupyter Notebook

---

## 6. Machine Learning Algorithms Implemented
* **Logistic Regression (Default / Unweighted):** Mandatory baseline binary classifier (`max_iter=1000, random_state=42`).
* **Logistic Regression (Balanced — Selected & Deployed):** Mandatory classifier with `class_weight="balanced"` (`max_iter=1000, random_state=42`) to counteract the 87.7% / 12.3% class imbalance.
* **Feature Engineering Comparison:** Tested raw features vs. raw + 4 engineered ratios (`job_stability_ratio`, `income_per_exp_yr`, `career_start_age`, `house_tenure_ratio`). Both scored identical test ROC-AUC (**0.6237**, change `0.0000`) with `0.0000` precision/recall/F1 at `0.50`, so the streamlined raw-feature pipeline was retained.

---

## 7. Model Evaluation Results
Evaluated on the stratified hold-out test set (**50,400 rows**; 44,201 non-defaults, 6,199 defaults):

| Model Configuration | Threshold | ROC-AUC | PR-AUC | Precision (1) | Recall (1) | F1-Score (1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (predict all `0`) | — | — | — | 0.0000 | 0.0000 | 0.0000 *(Acc: 0.8770)* |
| LR (default) | 0.50 | 0.6237 | 0.1886 | 0.0000 | 0.0000 | 0.0000 |
| LR (default) | 0.30 | 0.6237 | 0.1886 | 0.2873 | 0.0127 | 0.0244 |
| **LR (balanced) — Deployed** | **0.50** | **0.6242** | **0.1838** | **0.1655** | **0.6077** | **0.2601** |
| LR (balanced) | 0.30 | 0.6242 | 0.1838 | 0.1297 | 0.9605 | 0.2285 |

**Confusion Matrix & Threshold Trade-Offs (Balanced LR):**

| Threshold | Flag Rate | Accuracy | Precision (1) | Recall (1) | False Positives (FP) | False Negatives (FN) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.50** | 45.17% | 0.5748 | 0.1655 | 0.6077 | 18,999 | 2,432 |
| **0.45** | 60.73% | 0.4552 | 0.1528 | 0.7543 | 25,933 | 1,523 |
| **0.40** | 73.65% | 0.3513 | 0.1431 | 0.8568 | 31,808 | 888 |
| **0.30** | 91.10% | 0.2022 | 0.1297 | 0.9605 | 39,962 | 245 |

*At `0.50`: `TN = 25,202`, `FP = 18,999`, `FN = 2,432`, `TP = 3,767`.*

---

## 8. Justification for the Selected Model
**Balanced Logistic Regression** (`class_weight="balanced"`) was selected as the deployed model because:
* **Regulatory & business interpretability:** Linear log-odds coefficients let loan officers and stakeholders see which factors push estimated risk up or down.
* **Actionable recall on imbalanced data:** Unweighted Logistic Regression at `0.50` catches `0%` of defaults, whereas balanced weighting catches **60.77%** of actual defaults (`3,767 / 6,199`) at `0.50` while slightly improving ROC-AUC (`0.6242` vs. `0.6237`).
* **Threshold flexibility:** Calibrated probability outputs allow the consortium to tune the review cutoff via the Streamlit slider to match loan-officer staffing capacity.

---

## 9. Application Description
`app.py` loads `alpha_dreamers_lr_pipeline.joblib` using `@st.cache_resource` so inference uses the exact preprocessing pipeline fitted during training. Features include:
* Structured two-column input form covering all 11 predictors with numeric bounds and dropdowns for 28 states, 316 cities, and 51 professions.
* Interactive **Decision Threshold** slider (`0.10`–`0.90`, default `0.50`).
* Consistency warnings (e.g., if `CURRENT_JOB_YRS > Experience + 1`) and `try/except` prediction error handling.
* Clear separation of **Estimated Default Probability (%)** and explanatory **Risk Category** (`Elevated Risk – Manual Review` vs. `Lower Risk – Standard Queue`).
* No sensitive or personal banking records are stored or exposed.

---

## 10. Instructions for Running Locally
```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. (Optional) Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run app.py
```

---

## 11. Screenshots of the Application

```markdown
![Elevated Risk Example]
<img width="1366" height="768" alt="Screenshot (83)" src="https://github.com/user-attachments/assets/650c808e-67c0-4a76-979f-81b6d40a3d85" />

![Lower Risk Example]
<img width="1366" height="768" alt="Screenshot (78)" src="https://github.com/user-attachments/assets/086f7e1b-289d-4ddc-ae39-93943732e4c3" />

```

---

## 12. Live Deployed Application Link
* **Streamlit Community Cloud:** [https://loan-default-prediction-system-app-qxh69mv8cduxwuktnb9swt.streamlit.app/](https://loan-default-prediction-system-app-qxh69mv8cduxwuktnb9swt.streamlit.app/)

---

## 13. Project Limitations & Possible Future Improvements
**Current Limitations:**
* **Prototype status:** Intended strictly as an educational decision-support prototype, not a validated production credit-scoring system.
* **Moderate discrimination:** ROC-AUC of `0.6242` and PR-AUC of `0.1838` mean probabilities serve as rough triage signals rather than definitive predictions.
* **Data provenance & anomalies:** External source/collection dates and `Income` currency/period are undocumented; **32,189 records (12.77%)** have `Age − Experience < 18`.
* **Representativeness & fairness:** Geographic features use Indian `CITY`/`STATE` labels and carry the largest model weights (`CITY_Bhubaneswar +1.215`, `CITY_Gandhinagar −1.310`), which alongside `Age` and `Married/Single` can act as proxies for demographic disparities without formal bias audits.

**Possible Future Improvements:**
* Enrich data with loan amount, interest rate, debt-to-income ratio, and bureau repayment history.
* Compare regularized Logistic Regression against calibrated tree ensembles (e.g., Random Forest, Gradient Boosting) while preserving explainability (e.g., SHAP).
* Apply group-level fairness diagnostics and drift monitoring across demographic and geographic segments.
* Clean or validate `Age − Experience < 18` records and establish documented data-collection governance.
