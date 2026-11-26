# Cardiovascular Disease Risk Classification & Comparative ML System

An end-to-end machine learning classification system that predicts cardiovascular disease (CVD) risk from patient clinical records (`Datasets/cardio_train.csv`) and compares four classification algorithms: **Decision Tree Induction**, **Bayesian Classification (Naive Bayes)**, **K-Nearest Neighbor (KNN)**, and **Artificial Neural Networks (ANN)**.

---

## 1. Dataset & Risk Factor Analysis

- **Source**: `Datasets/cardio_train.csv` (70,000 patient records, 13 columns, `;`-delimited).
- **Target Variable**: `cardio` (`0` = No CVD, `1` = CVD), nearly balanced (50.03% negative, 49.97% positive).
- **Clinical Features**:
  - **Demographics & Anthropometrics**: `age` (days), `gender` (1 = Female, 2 = Male), `height` (cm), `weight` (kg).
  - **Hemodynamics**: `ap_hi` (systolic blood pressure, mmHg), `ap_lo` (diastolic blood pressure, mmHg).
  - **Metabolic & Lifestyle**: `cholesterol` (1: normal, 2: above normal, 3: well above normal), `gluc` (1–3), `smoke`, `alco`, `active` (binary).

---

## 2. Data Cleaning, Preprocessing & Feature Engineering

Implemented in `src/preprocessing.py`:

1. **Deduplication & Identifier Removal**: Dropped `id` and removed 24 exact duplicate rows (`70,000` -> `69,976`).
2. **Physiological Outlier Filtering**:
   - Blood pressure: retained `ap_hi` in `[60, 250]`, `ap_lo` in `[40, 200]`, and `ap_hi > ap_lo` (`69,976` -> `68,648`).
   - Anthropometrics: retained `height` in `[120, 220]` cm and `weight` in `[30, 200]` kg (`68,648` -> `68,592`).
   - Total removed: `1,408` anomalous/duplicate records (`2.01%`).
3. **Feature Engineering**:
   - `age_years = age / 365.25`
   - `bmi = weight / (height / 100)^2`
   - `pulse_pressure = ap_hi - ap_lo`
   - `map_pressure = (ap_hi + 2 * ap_lo) / 3` (Mean Arterial Pressure)
   - `is_male = (gender == 2).astype(int)`
4. **Leak-Free Preprocessing (`ColumnTransformer`)**:
   - `StandardScaler` on continuous numeric features (`age_years`, `height`, `weight`, `bmi`, `ap_hi`, `ap_lo`, `pulse_pressure`, `map_pressure`).
   - `OneHotEncoder(drop="first")` on ordinal/categorical lab levels (`cholesterol`, `gluc`).
   - Passthrough on binary indicators (`is_male`, `smoke`, `alco`, `active`).

---

## 3. Model Implementations & Validation Setup

Implemented in `src/models.py` and `src/evaluation.py` using a **stratified 80/20 train-test split** (`54,873` train / `13,719` test) and **5-fold Stratified Cross-Validation** on the training set:

1. **Decision Tree Induction (`DecisionTreeClassifier`)**: Gini criterion, `max_depth=8`, `min_samples_split=40`, `min_samples_leaf=20`.
2. **Bayesian Classification (`GaussianNB`)**: Gaussian Naive Bayes assuming conditional independence across scaled features.
3. **K-Nearest Neighbor (`KNeighborsClassifier`)**: `n_neighbors=25`, distance-weighted Euclidean (`minkowski`, `p=2`).
4. **Artificial Neural Network (`MLPClassifier`)**: 2 hidden layers `(64, 32)` with ReLU activation, Adam optimizer, L2 regularization (`alpha=1e-3`), and early stopping.

---

## 4. Comparative Performance Results

### 5-Fold Stratified Cross-Validation (Training Set, `n = 54,873`)

| Model | Accuracy (Mean ± Std) | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Artificial Neural Network** | **0.7348 ± 0.0054** | 0.7460 | **0.7039** | **0.7242** | **0.8002** |
| **Decision Tree** | 0.7273 ± 0.0049 | 0.7481 | 0.6776 | 0.7108 | 0.7923 |
| **K-Nearest Neighbor** | 0.7193 ± 0.0049 | 0.7325 | 0.6816 | 0.7061 | 0.7801 |
| **Naive Bayes** | 0.7151 ± 0.0042 | **0.7635** | 0.6148 | 0.6811 | 0.7779 |

### Hold-Out Test Set Evaluation (`n = 13,719`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Confusion Matrix (TN / FP / FN / TP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Artificial Neural Network** | **0.7318** | 0.7407 | **0.7046** | **0.7222** | **0.7990** | `5257 / 1674 / 2005 / 4783` |
| **Decision Tree** | 0.7260 | 0.7415 | 0.6850 | 0.7122 | 0.7912 | `5310 / 1621 / 2138 / 4650` |
| **K-Nearest Neighbor** | 0.7219 | 0.7325 | 0.6899 | 0.7106 | 0.7786 | `5221 / 1710 / 2105 / 4683` |
| **Naive Bayes** | 0.7201 | **0.7691** | 0.6207 | 0.6869 | 0.7812 | `5666 / 1265 / 2575 / 4213` |

Generated visualizations are saved in `outputs/figures/`:
- `01_eda_distributions.png`
- `02_model_comparison.png`
- `03_confusion_matrices.png`
- `04_roc_curves.png`
- `05_feature_importance.png`

---

## 5. Feature Importance & Clinical Interpretation

- **Artificial Neural Network (Permutation Importance, ROC-AUC drop)**:
  - Top drivers: `age_years` (`0.0392`), `cholesterol` (`0.0349`), `pulse_pressure` (`0.0265`), `map_pressure` (`0.0256`), `ap_hi` (`0.0154`), `weight` (`0.0138`), and `ap_lo` (`0.0123`).
- **Decision Tree (Gini Impurity Importance)**:
  - Strongly dominated by `ap_hi` (`0.7325`), followed by `age_years` (`0.1331`), `cholesterol` (`0.0705`), and `bmi` (`0.0222`).
- **Clinical Takeaway**: Hemodynamic load (systolic BP, pulse pressure, mean arterial pressure), chronological age, and cholesterol levels are the primary predictors of cardiovascular risk, aligning with established clinical cardiology guidelines.

---

## 6. Strengths, Weaknesses & Limitations

| Technique | Strengths | Weaknesses / Limitations |
| :--- | :--- | :--- |
| **Artificial Neural Network (MLP)** | Captures non-linear interactions across hemodynamics, age, and labs; best F1 (`0.7222`), Recall (`0.7046`), and ROC-AUC (`0.7990`). | Higher training time; lower intrinsic interpretability (requires permutation/SHAP explanations); sensitive to feature scaling. |
| **Decision Tree** | Fast training (`0.24s`), human-readable decision rules, handles non-linear thresholds naturally without scaling. | Axis-aligned splits over-rely on `ap_hi` (`73.2%` Gini share) and miss smooth linear combinations like pulse/MAP interactions. |
| **K-Nearest Neighbor** | Non-parametric, adapts to local patient neighborhoods without distributional assumptions. | Slow inference on large cohorts (`O(N)` distance calculations); degrades in higher dimensions if noisy features are uninformative. |
| **Naive Bayes** | Extremely fast, highest Precision (`0.7691`), low variance across folds. | Strong conditional independence assumption is violated by correlated BP metrics (`ap_hi`, `ap_lo`, `pulse_pressure`, `map_pressure`), causing lower Recall (`0.6207`). |

---

## 7. Conceptual Intelligent Healthcare Prediction System

Implemented in `src/predict_system.py` (`PatientRecord` and `CardioRiskPredictor`) using the persisted best model (`outputs/best_model.joblib`):

```mermaid
flowchart LR
    A["Patient Clinical Input<br/>(Age, BP, Labs, Lifestyle)"] --> B["Input Validation<br/>& Range Checks"]
    B --> C["Feature Engineering<br/>(BMI, Pulse Pressure, MAP)"]
    C --> D["Trained ANN Pipeline<br/>(Scaler + OneHot + MLP)"]
    D --> E["Risk Stratification<br/>Low (<0.35) / Moderate / High (>=0.65)"]
    E --> F["Clinical Decision Support<br/>Risk Flags + Follow-up Guidance"]
```

---

## 8. How to Run

```bash
# Run the full training, CV, evaluation, plotting, and prediction demo
uv run python main.py

# Launch the interactive Streamlit dashboard
uv run streamlit run app.py

# Run unit tests
uv run python -m unittest discover -s tests
```
