# ✈️ SkyHigh – Flight Delay Prediction

SkyHigh is an end-to-end Machine Learning project that predicts the probability of flight delays using historical flight data. The project combines exploratory data analysis, feature engineering, machine learning pipelines, and model evaluation to build a robust flight delay prediction system.

> 🚧 **Project Status:** In Development  
> Current Progress: Data Processing, EDA, Feature Engineering, Model Training & Evaluation Completed.

---

## 📌 Problem Statement

Flight delays can cause inconvenience to passengers and operational challenges for airlines. The goal of this project is to predict whether a scheduled flight is likely to be delayed based on historical flight information such as:

- Airline
- Origin Airport
- Destination Airport
- Departure Time
- Arrival Time
- Flight Distance
- Flight Duration
- Date-related features

The final application will provide the **probability of delay** instead of only a binary prediction.

---

## 📂 Project Structure

```text
SkyHigh/
│
├── artifacts/
│   ├── best_model.pkl
│   ├── final_model.pkl
│   |__ preprocessor.pkl
│
├── data/
│   ├── flight_cleaned.csv
│   ├── flight_data_2024.csv
│   └── flight_feature_readme.csv
│
├── notebook/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_preprocessing.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_model_evaluation.ipynb
│   └── catboost_info/
│
├── .gitignore
└── README.md
```

---

## 📊 Exploratory Data Analysis

EDA was performed to understand the characteristics of flight operations and identify patterns associated with delays.

The analysis includes:

- Flight distribution by month
- Flight distribution by airline
- Flight distribution by day of week
- Top origin airports
- Top destination airports
- Flight distance distribution
- Scheduled departure hour distribution
- Scheduled flight duration distribution
- Target class distribution
- Airline vs Delay Rate
- Month vs Delay Rate
- Day vs Delay Rate
- Correlation Heatmap

---

## ⚙️ Feature Engineering

The following features were engineered for model training:

- Departure Hour
- Arrival Hour
- Departure Period
- Distance Category
- Weekend Indicator
- Route Feature

Categorical variables were encoded using **One-Hot Encoding**, while numerical features were passed through appropriate preprocessing pipelines using **ColumnTransformer**.

---

## 🤖 Machine Learning Models

The following models were trained and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- CatBoost
- XGBoost

After comparison, **XGBoost** was selected as the final model.

---

## 📈 Model Evaluation

Class imbalance was handled using **scale_pos_weight** in XGBoost.

Different probability thresholds were evaluated before selecting the final model.

### Final Performance

| Metric | Score |
|---------|------:|
| Accuracy | 66% |
| Precision | 32% |
| Recall | 66% |
| F1 Score | 43% |
| ROC-AUC | 71% |

The final model focuses on improving the detection of delayed flights while maintaining good overall discriminative performance.

---

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- CatBoost
- Jupyter Notebook
- Joblib

---

## 📌 Dataset

The dataset used for this project contains historical flight records for the year 2024.

> **Note:** The complete dataset is not included in this repository due to its large size. It can be downloaded from the original source.

---

## 🚀 Upcoming Features

- Production-ready project structure (`src/`)
- Logging and exception handling
- Prediction pipeline
- Flask web application
- Docker support
- Deployment on Render
- Interactive UI for predicting flight delays

---

## 📬 Author

**Ankita Mohanty**