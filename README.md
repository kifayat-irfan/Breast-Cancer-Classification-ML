# 🎗️ Breast Cancer Prediction using Machine Learning

## 📌 Project Overview
This project classifies breast cancer tumors into "Malignant" and "Benign" categories using the Breast Cancer Wisconsin dataset. It has two parts: first, a **hyperparameter tuning experiment** with an SGDClassifier (30 runs over learning rate, max iterations, and tolerance), and second, a **comparison of seven machine learning algorithms** to find the most reliable model.

## 📊 Dataset
The **Breast Cancer Wisconsin** dataset (the `data.csv` version from Kaggle — not included in this repo), with 30 numeric features per tumor (mean, standard error, and worst values for radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension). Labels: `M` (Malignant) → 1, `B` (Benign) → 0.

## 🛠️ Technology Stack
- Language: Python 3.x
- Environment: Jupyter Notebook
- Libraries:
  - `Pandas` & `NumPy` (data manipulation)
  - `Scikit-Learn` (ML models, train-test split, StandardScaler)
  - `XGBoost` (gradient boosting)
  - `Matplotlib` & `Seaborn` (visualization)

## 🔬 What the Notebook Does
1. **EDA** — class distribution (bar + pie charts), feature distributions (Benign vs Malignant), and a full correlation heatmap.
2. **Preprocessing** — drops the `id` column, encodes diagnosis as 1/0, 80/20 stratified train-test split (`random_state=42`), `StandardScaler` applied to features.
3. **SGDClassifier tuning** — 30 runs over `eta0` × `max_iter` × `tol` (hinge loss, constant learning rate), with accuracy across runs, an accuracy heatmap, convergence analysis, confusion matrices, a classification report, and feature importance from the best run's coefficients. The best run is saved as `best_model.pkl`.
4. **Seven-model comparison** — Logistic Regression, KNN, Naive Bayes, SVM, Decision Tree, Random Forest, and XGBoost, each trained on the scaled data and evaluated with accuracy, confusion matrix, and full classification report (precision, recall, F1-score). All models are saved as `.pkl` files, and the results table is exported to `model_performance_comparison.csv`.
5. **Inference demo** — a sample new-patient prediction using the saved `best_model.pkl` + `scaler.pkl`.

## 📊 Key Results
Honest note: **three models tied** — SVM, Random Forest, and XGBoost all reached **97.37%** test accuracy (full table in `model_performance_comparison.csv`). I selected **SVM** as the deployment model since it was first in the tie order. Remaining scores: Logistic Regression 96.49%, KNN 95.61%, Naive Bayes and Decision Tree 92.11%.

## 📁 Project Structure
- `Breast_Cancer_SGD_Assignment 44.ipynb` — complete step-by-step implementation.
- `best_model.pkl` — the best SGDClassifier from the tuning experiment.
- `svm_model.pkl`, `random_forest_model.pkl`, `xgboost_model.pkl`, `logistic_regression_model.pkl`, `knn_model.pkl`, `naive_bayes_model.pkl`, `decision_tree_model.pkl` — all seven trained models.
- `scaler.pkl` — the fitted StandardScaler for preprocessing new data.
- `model_performance_comparison.csv` — accuracy table of all seven models.

## 🚀 How to Run
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Download the Breast Cancer Wisconsin `data.csv` from Kaggle and place it next to the notebook.
4. Run the `.ipynb` file in Jupyter Notebook.
