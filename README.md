# 🎗️ Breast Cancer Prediction using Machine Learning

## 📌 Project Overview
This project focuses on the classification of breast cancer tumors into "Malignant" and "Benign" categories. Using a high-dimensional dataset, I implemented and compared seven different machine learning algorithms to determine which one provides the most reliable predictions for medical diagnosis.

## 🛠️ Technology Stack
- Language: Python 3.x
- Environment: Jupyter Notebook (Anaconda)
- Libraries:
  - `Pandas` & `NumPy` (Data Manipulation)
  - `Scikit-Learn` (ML Models & Preprocessing)
  - `XGBoost` (Gradient Boosting)
  - `Matplotlib` & `Seaborn` (Data Visualization)

## 🧪 Models Evaluated
To find the best performing model, the following algorithms were implemented:
1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Naive Bayes
4. Support Vector Machine (SVM) 🏆 (Best Performer)
5. Decision Tree
6. Random Forest
7. XGBoost

## 📊 Key Results
- Winning Model: Support Vector Machine (SVM)
- Highest Accuracy: 97.37%
- Evaluation Metrics: Accuracy, Confusion Matrix, Precision, Recall, and F1-Score.

## 📁 Project Structure
- `Breast_Cancer_SGD_Assignment.ipynb`: Complete step-by-step implementation.
- `scaler.pkl`: Saved StandardScaler for future data preprocessing.
- `svm_model.pkl`: The best-trained SVM model saved for deployment.
- `model_performance_comparison.csv`: Comparison table of all models.

## 🚀 How to Run
1. Clone this repository.
2. Install dependencies: `pip install pandas scikit-learn xgboost seaborn matplotlib`.
3. Run the `.ipynb` file in Jupyter Notebook.
