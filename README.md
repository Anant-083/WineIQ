# 🍷 WineIQ: Explainable Wine Quality Intelligence

### An End-to-End Machine Learning Project for Wine Quality Prediction, Explainability, and Model Reliability

WineIQ is a machine learning project that investigates how physicochemical properties influence wine quality predictions.

Rather than focusing exclusively on achieving high accuracy, WineIQ emphasizes **reproducible experiments, leakage-aware evaluation, model interpretability, and honest performance analysis**.

The project compares multiple machine learning algorithms, investigates ensemble learning, and provides an interactive Streamlit application for predicting wine quality.

---

## 🎯 Project Objectives

WineIQ aims to answer five important questions:

1. Can physicochemical measurements predict wine quality?
2. Which machine learning algorithms perform best?
3. Does combining multiple models improve prediction accuracy?
4. Which chemical properties influence model predictions?
5. How reliable are the model's predictions and confidence estimates?

The project explores these questions through systematic experimentation rather than relying on a single accuracy score.

---

## ✨ Key Features

- Seven-class wine quality prediction
- Three-class quality classification
- Duplicate-aware train/test splitting
- Chemistry-inspired feature engineering
- Random Forest, XGBoost, LightGBM, and CatBoost
- Group-aware stacking ensemble
- SHAP explainability
- Confusion matrix and prediction error analysis
- Confidence calibration analysis
- Automated testing with Pytest
- Interactive Streamlit dashboard
- CPU-compatible local training

---

## 📊 Dataset

**Source:** UCI Machine Learning Repository, Wine Quality Dataset

The dataset contains physicochemical measurements and sensory quality scores for Portuguese red and white wines.

| Property | Value |
|---|---|
| Red wine samples | 1,599 |
| White wine samples | 4,898 |
| Total samples | 6,497 |
| Original chemical features | 11 |
| Target | Wine quality |
| Observed quality scores | 3–9 |
| Missing values | 0 |
| Exact duplicate rows | 1,177 |

### Chemical Features

1. Fixed acidity
2. Volatile acidity
3. Citric acid
4. Residual sugar
5. Chlorides
6. Free sulfur dioxide
7. Total sulfur dioxide
8. Density
9. pH
10. Sulphates
11. Alcohol

The project also includes wine type as a predictive feature.

### Quality Distribution

| Quality Score | Samples |
|---|---:|
| 3 | 30 |
| 4 | 216 |
| 5 | 2,138 |
| 6 | 2,836 |
| 7 | 1,079 |
| 8 | 193 |
| 9 | 5 |

The dataset is strongly imbalanced.

Most observations belong to quality classes 5 and 6, while extreme quality scores contain relatively few samples.

This imbalance is an important consideration when evaluating model performance.

---

## 🧪 Feature Engineering

WineIQ introduces six chemistry-inspired features.

| Feature | Description |
|---|---|
| Total Acidity | Fixed acidity + volatile acidity |
| Free SO₂ Ratio | Free sulfur dioxide / total sulfur dioxide |
| Sugar-Alcohol Ratio | Residual sugar / alcohol |
| Sulphate-Acidity Ratio | Sulphates / total acidity |
| Density-Alcohol Interaction | Density × alcohol |
| Chloride-Sulphate Ratio | Chlorides / sulphates |

These features are intended to capture relationships between existing chemical measurements.

They are modeling hypotheses rather than established causal relationships.

The resulting dataset contains 19 columns, including the target and wine type.

---

## 🛡️ Leakage-Aware Evaluation

Data leakage can produce misleading machine learning results.

WineIQ addresses one important source of leakage by grouping observations with identical predictor values.

### Methodology

1. Load the original datasets.
2. Identify groups of identical feature observations.
3. Assign each group to either training or testing.
4. Perform feature engineering.
5. Train models using training observations.
6. Evaluate models on the held-out observations.

The split uses:

- `GroupShuffleSplit`
- Test fraction: 20% of groups
- Random seed: 42

This prevents identical predictor observations from appearing on both sides of the split.

**Important:** Group-aware splitting reduces this specific leakage risk. It does not guarantee that every possible source of data leakage or distribution bias has been eliminated.

---

## 🤖 Machine Learning Models

WineIQ evaluates four individual machine learning classifiers.

### Random Forest

An ensemble of decision trees used as a baseline.

### XGBoost

A gradient-boosted tree model designed to learn nonlinear relationships.

### LightGBM

A gradient-boosting framework evaluated for multiclass wine quality prediction.

### CatBoost

A gradient-boosted decision tree model that achieved the strongest overall results in the initial seven-class experiments.

---

## 🏆 Experimental Results

### Seven-Class Wine Quality Prediction

The primary task predicts the exact quality score from 3 to 9.

| Model | Accuracy | Macro-F1 | QWK | MAE |
|---|---:|---:|---:|---:|
| Random Forest | 55.48% | 0.2410 | 0.5124 | 0.4786 |
| XGBoost | 55.24% | 0.2378 | 0.5011 | 0.4880 |
| LightGBM | 55.94% | **0.2931** | 0.5145 | 0.4833 |
| **CatBoost** | **56.41%** | 0.2392 | **0.5190** | **0.4716** |
| Stacking Ensemble | 39.01% | 0.2359 | 0.4593 | 0.9005 |

### Key Findings

**CatBoost achieved the strongest overall performance** in the initial experiments.

It obtained:

- 56.41% exact-score accuracy
- 0.5190 quadratic weighted kappa
- 0.4716 mean absolute error

LightGBM achieved the highest Macro-F1.

This highlights why model evaluation should consider multiple metrics rather than accuracy alone.

---

## ❓ Why Is Accuracy Around 56%?

A common question is why the project achieves approximately 56% accuracy despite using advanced machine learning algorithms.

There are several important considerations.

### 1. Seven-Class Classification

The model must predict one of seven possible quality scores.

Predicting the exact score is more demanding than predicting a broad quality category.

### 2. Subjective Quality Labels

Wine quality scores originate from sensory evaluations.

Physicochemical measurements cannot necessarily explain every aspect of human sensory judgment.

### 3. Class Imbalance

Some quality scores have very few training examples.

For example, the complete dataset contains only five observations with quality score 9.

### 4. Duplicate-Aware Splitting

WineIQ groups identical predictor observations before splitting the data.

This makes the evaluation more conservative with respect to duplicate leakage.

### 5. Exact Accuracy Is Not the Entire Story

Wine quality is an ordered target.

Predicting quality 6 instead of 7 is less severe than predicting quality 3 instead of 9.

Therefore, WineIQ also evaluates:

- Mean absolute error
- Quadratic weighted kappa
- Macro-F1
- Weighted F1
- Per-class recall

**The project's objective is not to maximize a headline number at the expense of reliable evaluation.**

---

## 🎯 Three-Class Quality Prediction

WineIQ also investigates a simplified classification task.

| Category | Quality Scores |
|---|---|
| Low | 3–5 |
| Medium | 6 |
| High | 7–9 |

### CatBoost Results

| Metric | Result |
|---|---:|
| Accuracy | 59.60% |
| Macro-F1 | 0.5862 |
| Low Recall | 68% |
| Medium Recall | 60% |
| High Recall | 45% |

The three-class experiment provides an alternative perspective on wine quality prediction.

However, its accuracy should not be directly compared with seven-class accuracy as though both measure the same task.

---

## 🧠 Stacking Ensemble Experiment

WineIQ investigates whether combining several models improves predictive performance.

The stacking architecture contains:

### Base Models

- Random Forest
- XGBoost
- LightGBM
- CatBoost

### Meta-Learner

Logistic Regression

The base models generate out-of-fold prediction probabilities using grouped cross-validation.

These probabilities become the input features for the meta-learner.

### Results

| Metric | Stacking Ensemble |
|---|---:|
| Accuracy | 39.01% |
| Macro-F1 | 0.2359 |
| QWK | 0.4593 |
| MAE | 0.9005 |

### Why Did Stacking Underperform?

The stacking ensemble performed worse than the strongest individual models.

Possible explanations include:

- Similar prediction errors among base models
- Limited examples for rare classes
- Increased model complexity
- Class balancing in the original meta-learner
- Differences between training-fold and holdout prediction distributions

These explanations remain hypotheses and require further experiments.

### Key Learning

**A more complex ensemble does not automatically produce better predictions.**

This negative result is retained as part of the project's experimental findings.

CatBoost remains the preferred model for the current application.

---

## 🔬 Explainable AI with SHAP

WineIQ uses SHAP to investigate how individual features influence model predictions.

SHAP analysis includes:

- Global feature importance
- Individual prediction explanations
- Feature contribution visualization

The explainability notebook uses the trained CatBoost model.

SHAP values describe the model's learned behavior.

They do not establish causal relationships between chemical properties and wine quality.

---

## 📈 Error Analysis and Calibration

WineIQ evaluates prediction reliability beyond classification accuracy.

### Error Analysis

The project investigates:

- Confusion matrices
- Prediction error distributions
- Mean absolute error
- Predictions within one quality point
- Per-class performance

### Confidence Calibration

The project compares predicted confidence with observed accuracy.

A well-calibrated model should produce confidence estimates that correspond approximately to its empirical correctness rate.

Calibration analysis helps identify whether the model is overconfident or underconfident.

The current calibration plots are descriptive and should be interpreted alongside the number of observations in each confidence interval.

---

## 🌐 Interactive Streamlit Application

WineIQ includes a local web application built using Streamlit.

### Application Features

- Enter wine chemistry measurements
- Select red or white wine
- Predict the quality score
- Display Low / Medium / High categories
- Visualize prediction probabilities
- Inspect engineered features
- Compare model performance
- Read project methodology and limitations

The application uses the saved seven-class CatBoost classifier.

It performs inference without retraining the model.

### Run the Application

```powershell
python -m streamlit run app.py
```

Open the local URL displayed by Streamlit.

---

## 📁 Project Structure

```text
Wine_Quality/
│
├── data/
│   ├── raw/
│   │   ├── winequality-red.csv
│   │   ├── winequality-white.csv
│   │   └── winequality.names
│   └── processed/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_leak_free_split_and_baselines.ipynb
│   ├── 03_stacking_ensemble.ipynb
│   ├── 04_shap_explainability.ipynb
│   └── 05_error_analysis_and_calibration.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── models.py
│   ├── evaluation.py
│   └── stacking.py
│
├── scripts/
│   └── download_data.py
│
├── tests/
│   ├── test_data.py
│   ├── test_splits.py
│   └── test_metrics.py
│
├── models/
│
├── reports/
│   └── figures/
│
├── app.py
├── config.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### Requirements

- Python 3.12
- Windows, Linux, or macOS
- CPU-compatible scientific Python environment

The project was developed for local CPU execution.

### 1. Clone the Repository

```powershell
git clone https://github.com/YOUR_USERNAME/Wine-Quality-Prediction.git
cd Wine-Quality-Prediction
```

Replace `YOUR_USERNAME` with the actual repository owner.

### 2. Create a Conda Environment

```powershell
conda create --prefix .venv python=3.12 pip -y
conda activate .\.venv
```

### 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Download the Dataset

```powershell
python scripts/download_data.py
```

### 5. Run Automated Tests

```powershell
python -m pytest tests/ -v
```

During development, all 10 automated tests passed.

### 6. Open the Notebooks

```powershell
python -m jupyter notebook
```

Run the notebooks in numerical order.

### 7. Launch the Dashboard

The dashboard requires the trained CatBoost model artifact.

After generating the model in Notebook 02:

```powershell
python -m streamlit run app.py
```

---

## 🧪 Automated Testing

WineIQ includes tests covering:

- Dataset dimensions
- Missing values
- Wine type validation
- Feature engineering
- Duplicate grouping
- Group-aware splitting
- Split reproducibility
- Classification metrics

**Development test result: 10 passed.**

These tests provide basic coverage of the data-processing and evaluation utilities.

They do not constitute complete validation of every model or application component.

---

## 💻 Local Hardware

The project was developed using:

| Component | Specification |
|---|---|
| Processor | Intel Core i5-13420H |
| RAM | 16 GB |
| GPU | Not required |
| Python | 3.12 |
| Development Environment | VS Code |
| Training Device | CPU |

Model training uses controlled parallelism to make local experimentation manageable.

The stacking experiment is more computationally demanding because it fits multiple models across cross-validation folds.

---

## ⚠️ Limitations

1. Wine quality is based on subjective sensory scores.
2. The dataset contains substantial class imbalance.
3. Some quality classes have very few observations.
4. The available chemical measurements may not capture every factor affecting sensory quality.
5. The dataset is limited to the wines represented in the original study.
6. Group-aware splitting addresses duplicate leakage but not every possible evaluation bias.
7. SHAP explanations describe predictions rather than causality.
8. The stacking experiment did not improve performance.
9. Model confidence is not equivalent to guaranteed correctness.
10. The application is an educational demonstration rather than a commercial wine grading system.

---

## 🚀 Future Improvements

Planned experiments include:

- Optuna hyperparameter optimization
- Class-weighted training
- Ordinal regression
- Improved rare-class handling
- Additional grouped cross-validation
- Statistical uncertainty analysis
- Red-to-white and white-to-red transfer experiments
- More comprehensive calibration evaluation
- Expanded Streamlit explainability
- Improved automated integration testing
- Additional real-world datasets

These improvements will be evaluated separately rather than assumed to improve accuracy.

---

## 📚 Dataset Citation

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009).

*Modeling wine preferences by data mining from physicochemical properties.*

Decision Support Systems, 47(4), 547–553.

DOI: https://doi.org/10.1016/j.dss.2009.05.016

Dataset: UCI Machine Learning Repository, Wine Quality.

---

## ⭐ Final Takeaway

WineIQ demonstrates that machine learning experimentation involves more than selecting the algorithm with the highest accuracy.

The project investigates data quality, feature engineering, leakage prevention, model comparison, ensemble learning, explainability, and prediction reliability.

The results also illustrate an important lesson:

**More complex models are not necessarily more accurate, and honest evaluation is essential for building trustworthy machine learning systems.**

---

Built with Python, Scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, and Streamlit.
