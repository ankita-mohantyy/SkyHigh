# SkyHigh – Predict Flight Arrival Delays

SkyHigh is an end-to-end Machine Learning project that predicts **flight departure delay (in minutes)** using historical flight data. The project follows a production-style ML workflow, including data ingestion, preprocessing, feature engineering, model training, prediction pipelines, and a Flask web application.

> **Project Status:** In Development  
> Data Ingestion, Data Transformation, Feature Engineering, Model Training & Prediction Pipeline Completed.  
> Flask UI Improvement, Model Improvement & Deployment in Progress.

---

# Problem Statement

Flight delays disrupt travel plans and airline operations. This project aims to predict the **expected arrival delay (in minutes)** for a scheduled flight based on historical flight information.

Instead of requiring users to enter numerous flight details, the application automatically retrieves the necessary flight information from the dataset using:

- Flight Date
- Airline
- Flight Route

The remaining features are populated automatically before making the prediction.

---

# Features

- End-to-End Machine Learning Pipeline
- Modular Project Structure
- Data Ingestion Pipeline
- Data Transformation Pipeline
- Feature Engineering
- Model Training & Evaluation
- Prediction Pipeline
- Custom Exception Handling
- Logging
- Flask Web Application
- Searchable Flight Route Selection

---

# Project Structure

```text
SkyHigh/
│
├── app.py
├── requirements.txt
├── setup.py
├── README.md
├── .gitignore
│
├── artifacts/
│   ├── train.csv
│   ├── test.csv
│   ├── preprocessor.pkl
│   ├── best_model.pkl
│   ├── final_model.pkl
│   └── model.pkl
│
├── data/
│   ├── flight_cleaned.csv
│   ├── flight_data_2024.csv
│   └── flight_feature_readme.csv
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_preprocessing.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_model_evaluation.ipynb
│   └── catboost_info/
│
├── templates/
│   └── index.html
│
└── src/
    ├── __init__.py
    ├── logger.py
    ├── exception.py
    ├── utils.py
    ├── feature_engineering.py
    │
    ├── components/
    │   ├── data_ingestion.py
    │   ├── data_transformation.py
    │   └── model_trainer.py
    │
    └── pipeline/
        ├── train_pipeline.py
        └── predict_pipeline.py
```

---

# Dataset

- Historical Flight Data (2024)
- ~7 Million Flight Records
- 35 Original Features

Some important attributes include:

- Airline
- Flight Date
- Origin Airport
- Destination Airport
- Scheduled Departure Time
- Scheduled Arrival Time
- Flight Distance
- Scheduled Elapsed Time
- Arrival Delay (Target)

---

# Exploratory Data Analysis

The project includes extensive EDA covering:

- Flight Distribution
- Delay Distribution
- Airline-wise Flight Analysis
- Flight Distance Analysis
- Scheduled Departure Time Analysis
- Correlation Analysis
- Missing Value Analysis
- Outlier Detection
- Feature Relationships

---

# Feature Engineering

Engineered features include:

- Departure Hour
- Arrival Hour
- Departure Time Bucket
- Distance Category
- Weekend Indicator
- Route Feature

Categorical features are transformed using:

- One-Hot Encoding

Numerical features are processed using:

- StandardScaler

The preprocessing pipeline is built using **ColumnTransformer** and stored as `preprocessor.pkl`.

---

# Machine Learning Models

Models trained:

- Linear Regression
- Ridge Regression
- Lasso Regression

Current Best Model:

**Ridge Regression**

Current Performance

| Metric | Score |
|---------|--------:|
| MAE | ~21.75 |
| RMSE | ~39.85 |
| R² Score | ~0.032 |

> The current baseline uses linear models. Tree-based ensemble models such as XGBoost and LightGBM will be explored to improve prediction performance.

---

# 🔄 ML Pipeline

```text
Raw Dataset
      │
      ▼
Data Ingestion
      │
      ▼
Data Transformation
      │
      ▼
Feature Engineering
      │
      ▼
Preprocessing Pipeline
      │
      ▼
Model Training
      │
      ▼
model.pkl
      │
      ▼
Prediction Pipeline
      │
      ▼
Flask Web App
```

---

# 🌐 Web Application

The Flask application allows users to predict flight departure delay using only a few inputs:

- 📅 Flight Date
- ✈️ Airline
- 🛫 Flight Route

The application automatically retrieves the remaining flight information before generating the prediction.

---

# 🛠️ Tech Stack

### Programming

- Python

### Data Processing

- Pandas
- NumPy

### Machine Learning

- Scikit-learn
- Joblib

### Visualization

- Matplotlib
- Seaborn

### Backend

- Flask

### Development

- VS Code
- Git
- GitHub

---

# 🚀 Future Improvements

- XGBoost Regressor
- LightGBM Regressor
- Hyperparameter Tuning
- Docker Support
- CI/CD Pipeline
- Cloud Deployment
- Interactive Dashboard
- Flight Delay Analytics

---

# 👩‍💻 Author

**Ankita Mohanty**
