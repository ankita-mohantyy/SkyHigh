# Overview

SkyHigh classifies whether a scheduled flight will arrive more than 15 minutes
late. The binary target is `is_delayed = 1` when `arr_delay > 15` minutes and
`0` otherwise. The Flask app accepts a flight date, airline, and route, then
shows the predicted class and probability of delay.

# Dataset

Training data is `data/flight_data_2024.csv`. Rows with a null `arr_delay` are
excluded, leaving 6,965,267 labeled flights. The test period contains
1,156,765 flights, of which 17.32% are delayed.

Place the required CSV at `data/flight_data_2024.csv` relative to the project
root. Dataset source: Flight Delay Dataset - 2024 (Kaggle), https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024. Download flight_data_2024.csv and place it at data/flight_data_2024.csv in the project root. The records are U.S. domestic flights for 2024.

The CSV must include these columns read by the app and classifier trainer:
`fl_date`, `op_unique_carrier`, `origin`, `origin_state_nm`, `dest`,
`dest_state_nm`, `crs_dep_time`, `crs_arr_time`, `crs_elapsed_time`, `distance`,
and `arr_delay`.

# Approach

## Leakage audit and features

The classifier uses only information available before departure: flight date,
carrier, origin and destination airports and states, scheduled departure and
arrival times, scheduled elapsed time, and distance. Date and scheduled-time
fields are transformed into calendar and hour/minute features. Categorical
features are one-hot encoded with unknown values ignored. Imputation,
scaling, and encoding are fitted inside a scikit-learn pipeline on training
data only. The fitted preprocessor produced 753 model features.

The following post-departure fields are excluded:

`dep_time`, `dep_delay`, `taxi_out`, `wheels_off`, `wheels_on`, `taxi_in`,
`arr_time`, `cancelled`, `cancellation_code`, `diverted`,
`actual_elapsed_time`, `air_time`, `carrier_delay`, `weather_delay`,
`nas_delay`, `security_delay`, and `late_aircraft_delay`.

## Split, validation, and models

The split is chronological: January-August for training, September-October
for validation, and November-December for the untouched test set. Due to
memory limits, model fitting used a stratified sample of 20,000 rows from
4,621,726 eligible training rows.

Tree models were compared using 3-fold `TimeSeriesSplit` on the training
sample. The best tree in this comparison, CatBoost, was tuned using
`RandomizedSearchCV` with 10 iterations and 3-fold temporal cross-validation.
The final model and decision threshold were selected using the validation
period only. XGBoost was selected with a decision threshold of
`0.5217357277870178`.

The models compared were a majority-class Dummy baseline, Logistic Regression,
Decision Tree, Random Forest, XGBoost, and CatBoost. Accuracy, precision,
recall, and F1 below use thresholds chosen on validation; ROC-AUC uses
predicted probabilities.

# Results

Test-set results:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy | 0.173230 | 0.173230 | 1.000000 | 0.295304 | 0.500000 |
| Logistic Regression | 0.547312 | 0.215208 | 0.609534 | 0.318104 | 0.595999 |
| Decision Tree | 0.424192 | 0.189423 | 0.708697 | 0.298943 | 0.548866 |
| Random Forest | 0.601961 | 0.224582 | 0.529109 | 0.315324 | 0.601447 |
| XGBoost | 0.592255 | 0.223129 | 0.545502 | 0.316712 | 0.601467 |
| CatBoost | 0.581206 | 0.220628 | 0.559745 | 0.316503 | 0.600182 |

The validation-selected XGBoost model has test ROC-AUC 0.601467. This is above
the 0.50 Dummy baseline, but is a modest signal.

# Limitations

Models were trained on a 20,000-row sample due to memory limits. ROC-AUC of
0.60 is a modest signal because scheduled-only features cannot see weather,
air traffic, or knock-on delays. Planned next steps are training on a larger
sample and adding historical route/carrier delay features computed from
training data only.

# How to run

Use Python with the pinned dependencies below. Keep the flight CSV and saved
classifier artifacts in the paths shown in the project structure.

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Train the classifier and create `artifacts/model_clf.pkl` and
`artifacts/preprocessor_clf.pkl`:

```powershell
python -m src.pipeline.train_classifier
```

Launch the Flask app:

```powershell
python app.py
```

# Project structure

```text
SkyHigh/
├── app.py
├── requirements.txt
├── README.md
├── artifacts/
│   ├── model_clf.pkl
│   └── preprocessor_clf.pkl
├── data/
│   └── flight_data_2024.csv
├── templates/
│   └── index.html
└── src/
    ├── feature_engineering.py
    ├── utils.py
    ├── components/
    │   ├── data_ingestion.py
    │   ├── data_transformation.py
    │   └── model_trainer.py
    └── pipeline/
        ├── predict_pipeline.py
        ├── train_classifier.py
        └── train_pipeline.py
```
