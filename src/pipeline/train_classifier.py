import gc
import os

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.feature_engineering import prepare_classifier_features


DATA_PATH = os.path.join("data", "flight_data_2024.csv")
MODEL_PATH = os.path.join("artifacts", "model_clf.pkl")
PREPROCESSOR_PATH = os.path.join("artifacts", "preprocessor_clf.pkl")
CHUNK_SIZE = 25_000
TRAIN_SAMPLE_SIZE = 20_000
CHUNK_SAMPLE_FRACTION = 0.01
RANDOM_STATE = 42
TARGET_COLUMN = "arr_delay"

RAW_FEATURE_COLUMNS = [
    "fl_date",
    "op_unique_carrier",
    "origin",
    "origin_state_nm",
    "dest",
    "dest_state_nm",
    "crs_dep_time",
    "crs_arr_time",
    "crs_elapsed_time",
    "distance",
]
NUMERIC_FEATURES = [
    "year",
    "month",
    "day",
    "day_of_week",
    "dep_hour",
    "dep_minute",
    "arr_hour",
    "arr_minute",
    "crs_elapsed_time",
    "distance",
]
CATEGORICAL_FEATURES = [
    "op_unique_carrier",
    "origin",
    "origin_state_nm",
    "dest",
    "dest_state_nm",
]
KEPT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
POST_DEPARTURE_COLUMNS = [
    "dep_time",
    "dep_delay",
    "taxi_out",
    "wheels_off",
    "wheels_on",
    "taxi_in",
    "arr_time",
    "cancelled",
    "cancellation_code",
    "diverted",
    "actual_elapsed_time",
    "air_time",
    "carrier_delay",
    "weather_delay",
    "nas_delay",
    "security_delay",
    "late_aircraft_delay",
]
SOURCE_COLUMNS = [
    "year",
    "month",
    "day_of_month",
    "day_of_week",
    "fl_date",
    "op_unique_carrier",
    "op_carrier_fl_num",
    "origin",
    "origin_city_name",
    "origin_state_nm",
    "dest",
    "dest_city_name",
    "dest_state_nm",
    "crs_dep_time",
    "dep_time",
    "dep_delay",
    "taxi_out",
    "wheels_off",
    "wheels_on",
    "taxi_in",
    "crs_arr_time",
    "arr_time",
    "arr_delay",
    "cancelled",
    "cancellation_code",
    "diverted",
    "crs_elapsed_time",
    "actual_elapsed_time",
    "air_time",
    "distance",
    "carrier_delay",
    "weather_delay",
    "nas_delay",
    "security_delay",
    "late_aircraft_delay",
]
READ_COLUMNS = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]
CATEGORICAL_RAW_COLUMNS = [
    "fl_date",
    "op_unique_carrier",
    "origin",
    "origin_state_nm",
    "dest",
    "dest_state_nm",
]


def read_data_chunks():
    dtypes = {column: "string" for column in CATEGORICAL_RAW_COLUMNS}
    dtypes.update(
        {
            "crs_dep_time": "float32",
            "crs_arr_time": "float32",
            "crs_elapsed_time": "float32",
            "distance": "float32",
            TARGET_COLUMN: "float32",
        }
    )
    return pd.read_csv(
        DATA_PATH,
        usecols=READ_COLUMNS,
        dtype=dtypes,
        chunksize=CHUNK_SIZE,
    )


def split_masks(frame):
    dates = frame["fl_date"]
    return {
        "train": dates.between("2024-01-01", "2024-08-31"),
        "validation": dates.between("2024-09-01", "2024-10-31"),
        "test": dates.between("2024-11-01", "2024-12-31"),
    }


def make_features(frame):
    return prepare_classifier_features(frame)


def make_target(frame):
    return (frame[TARGET_COLUMN].to_numpy(dtype=np.float32) > 15).astype(
        np.uint8
    )


def build_preprocessor():
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "one_hot_encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    dtype=np.float32,
                    sparse_output=True,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=1.0,
    )


def make_pipeline(classifier):
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def class_weight_values(y):
    counts = np.bincount(y, minlength=2)
    if not counts[1]:
        raise ValueError("The training sample contains no delayed flights.")
    return float(counts[0] / counts[1])


def collect_training_sample():
    split_counts = {
        name: np.zeros(2, dtype=np.int64)
        for name in ("train", "validation", "test")
    }
    candidate_chunks = []
    seed = RANDOM_STATE
    labeled_rows = 0

    for chunk in read_data_chunks():
        target_exists = chunk[TARGET_COLUMN].notna()
        labeled_rows += int(target_exists.sum())
        masks = split_masks(chunk)

        for split_name, mask in masks.items():
            selected_mask = mask & target_exists
            labels = (chunk.loc[selected_mask, TARGET_COLUMN] > 15).astype(
                np.uint8
            )
            split_counts[split_name] += np.bincount(
                labels.to_numpy(),
                minlength=2,
            )

        train_mask = masks["train"] & target_exists
        train_rows = chunk.loc[train_mask, READ_COLUMNS]
        if not train_rows.empty:
            labels = (train_rows[TARGET_COLUMN] > 15).astype(np.uint8)
            for class_value in (0, 1):
                class_rows = train_rows.loc[labels == class_value]
                if not class_rows.empty:
                    candidate_chunks.append(
                        class_rows.sample(
                            frac=CHUNK_SAMPLE_FRACTION,
                            random_state=seed + class_value,
                        )
                    )
        seed += 1
        del chunk

    candidates = pd.concat(candidate_chunks, ignore_index=True)
    candidate_labels = (candidates[TARGET_COLUMN] > 15).astype(np.uint8)
    if len(candidates) < TRAIN_SAMPLE_SIZE:
        raise ValueError(
            f"Only {len(candidates)} candidate training rows were sampled; "
            f"{TRAIN_SAMPLE_SIZE} are required."
        )

    sample_indices, _ = train_test_split(
        np.arange(len(candidates)),
        train_size=TRAIN_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
        stratify=candidate_labels,
    )
    training_rows = candidates.iloc[sample_indices].sort_values(
        "fl_date"
    ).reset_index(drop=True)
    X_train = make_features(training_rows)
    y_train = make_target(training_rows)
    del candidates, candidate_labels, training_rows, candidate_chunks
    gc.collect()
    return X_train, y_train, split_counts, labeled_rows


def print_class_balance(split_counts):
    print("Class balance by chronological split (is_delayed: count, percent)")
    for split_name, counts in split_counts.items():
        total = int(counts.sum())
        if total == 0:
            raise ValueError(f"The {split_name} split has no labeled rows.")
        not_delayed_percent = 100.0 * counts[0] / total
        delayed_percent = 100.0 * counts[1] / total
        print(
            f"{split_name}: 0={counts[0]:,} ({not_delayed_percent:.4f}%), "
            f"1={counts[1]:,} ({delayed_percent:.4f}%), total={total:,}"
        )


def model_pipelines(y_train):
    positive_weight = class_weight_values(y_train)
    classifiers = {
        "Dummy": DummyClassifier(strategy="prior"),
        "LogisticRegression": LogisticRegression(
            class_weight="balanced",
            max_iter=500,
            solver="liblinear",
            random_state=RANDOM_STATE,
        ),
        "DecisionTree": DecisionTreeClassifier(
            class_weight="balanced",
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=80,
            class_weight="balanced_subsample",
            min_samples_leaf=5,
            n_jobs=1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=80,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=positive_weight,
            objective="binary:logistic",
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=1,
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=100,
            depth=6,
            learning_rate=0.05,
            auto_class_weights="Balanced",
            loss_function="Logloss",
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
            random_seed=RANDOM_STATE,
        ),
    }
    return {
        name: make_pipeline(classifier)
        for name, classifier in classifiers.items()
    }


def search_space(model_name):
    if model_name == "DecisionTree":
        return {
            "classifier__max_depth": [8, 12, 16, 20, None],
            "classifier__min_samples_leaf": [5, 10, 20, 40],
            "classifier__criterion": ["gini", "entropy", "log_loss"],
            "classifier__max_features": [None, "sqrt", 0.8],
        }
    if model_name == "RandomForest":
        return {
            "classifier__n_estimators": [60, 80, 120],
            "classifier__max_depth": [12, 18, 24, None],
            "classifier__min_samples_leaf": [3, 5, 10, 20],
            "classifier__max_features": ["sqrt", 0.8],
        }
    if model_name == "XGBoost":
        return {
            "classifier__n_estimators": [60, 80, 120, 160],
            "classifier__max_depth": [3, 4, 5, 6],
            "classifier__learning_rate": [0.03, 0.05, 0.08],
            "classifier__subsample": [0.7, 0.8, 1.0],
        }
    return {
        "classifier__iterations": [80, 100, 140, 180],
        "classifier__depth": [4, 5, 6, 7],
        "classifier__learning_rate": [0.03, 0.05, 0.08],
        "classifier__l2_leaf_reg": [3, 5, 7, 9],
    }


def positive_probability(model, features):
    classes = model.named_steps["classifier"].classes_
    positive_index = int(np.flatnonzero(classes == 1)[0])
    return model.predict_proba(features)[:, positive_index]


def get_model_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )
    if thresholds.size == 0:
        return 0.5, 0.0
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    best_index = int(np.argmax(f1_values))
    return float(thresholds[best_index]), float(f1_values[best_index])


def collect_split_predictions(models, split_name):
    all_targets = []
    probabilities = {name: [] for name in models}
    rows_count = 0

    for chunk in read_data_chunks():
        mask = split_masks(chunk)[split_name] & chunk[TARGET_COLUMN].notna()
        selected = chunk.loc[mask, READ_COLUMNS]
        if selected.empty:
            continue
        features = make_features(selected)
        target = make_target(selected)
        rows_count += len(target)
        all_targets.append(target)
        for name, model in models.items():
            probabilities[name].append(
                positive_probability(model, features)
            )
        del chunk, selected, features, target

    if not all_targets:
        raise ValueError(f"No labeled rows in {split_name} split.")
    return (
        np.concatenate(all_targets),
        {
            name: np.concatenate(chunks)
            for name, chunks in probabilities.items()
        },
        rows_count,
    )


def classification_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.uint8)
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "f1": f1_score(y_true, predictions, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
    }


def train():
    print(f"Reading labeled flight rows from {DATA_PATH}")
    X_train, y_train, split_counts, labeled_rows = collect_training_sample()
    print(f"Rows remaining after dropping null arr_delay: {labeled_rows:,}")
    print_class_balance(split_counts)
    print("Kept source feature columns:")
    print(", ".join(RAW_FEATURE_COLUMNS))
    print(f"Derived model feature columns ({len(KEPT_FEATURES)} before encoding):")
    print(", ".join(KEPT_FEATURES))

    removed_columns = [
        column
        for column in SOURCE_COLUMNS
        if column not in RAW_FEATURE_COLUMNS
    ]
    print("Removed columns (target, post-departure, or outside approved features):")
    print(", ".join(removed_columns))
    print("Explicit post-departure leakage columns removed:")
    print(", ".join(POST_DEPARTURE_COLUMNS))
    print(f"Stratified training rows actually used: {len(y_train):,}")
    if np.unique(y_train).size != 2:
        raise ValueError("The sampled training data must contain both classes.")

    pipelines = model_pipelines(y_train)
    tree_names = ["DecisionTree", "RandomForest", "XGBoost", "CatBoost"]
    cv = TimeSeriesSplit(n_splits=3)
    tree_cv_scores = {}
    for name in tree_names:
        scores = cross_val_score(
            pipelines[name],
            X_train,
            y_train,
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            error_score="raise",
        )
        tree_cv_scores[name] = float(scores.mean())
        print(
            f"Training temporal CV ROC-AUC {name}: "
            f"folds={len(scores)}, mean={scores.mean():.6f}, "
            f"std={scores.std():.6f}"
        )

    best_tree_name = max(tree_cv_scores, key=tree_cv_scores.get)
    search = RandomizedSearchCV(
        estimator=pipelines[best_tree_name],
        param_distributions=search_space(best_tree_name),
        n_iter=10,
        scoring="roc_auc",
        cv=TimeSeriesSplit(n_splits=3),
        n_jobs=1,
        random_state=RANDOM_STATE,
        refit=True,
        error_score="raise",
        verbose=1,
    )
    search.fit(X_train, y_train)
    tuned_model = search.best_estimator_
    print(
        f"RandomizedSearchCV best tree: {best_tree_name}; "
        f"training-CV ROC-AUC={search.best_score_:.6f}; "
        f"iterations={search.n_iter}; folds=3; "
        f"parameters={search.best_params_}"
    )

    for pipeline in pipelines.values():
        pipeline.fit(X_train, y_train)
    comparison_models = dict(pipelines)
    comparison_models[f"{best_tree_name} (tuned)"] = tuned_model

    validation_targets, validation_probabilities, validation_rows = (
        collect_split_predictions(comparison_models, "validation")
    )
    if validation_rows != int(split_counts["validation"].sum()):
        raise RuntimeError("Validation row count changed between data passes.")

    thresholds = {}
    validation_f1 = {}
    for name, probabilities in validation_probabilities.items():
        thresholds[name], validation_f1[name] = get_model_threshold(
            validation_targets,
            probabilities,
        )
    selected_name = max(validation_f1, key=validation_f1.get)
    selected_threshold = thresholds[selected_name]
    print(
        f"Validation-selected model: {selected_name}; "
        f"threshold={selected_threshold:.8f}; "
        f"validation F1={validation_f1[selected_name]:.6f}"
    )

    final_models = dict(pipelines)
    final_thresholds = dict(thresholds)
    if selected_name.endswith(" (tuned)"):
        base_name = selected_name.removesuffix(" (tuned)")
        final_models[base_name] = tuned_model
        final_thresholds[base_name] = selected_threshold
    else:
        final_thresholds[selected_name] = selected_threshold
    del comparison_models, validation_probabilities, validation_targets
    gc.collect()

    test_targets, test_probabilities, test_rows = collect_split_predictions(
        final_models,
        "test",
    )
    if test_rows != int(split_counts["test"].sum()):
        raise RuntimeError("Test row count changed between data passes.")

    for name, model in final_models.items():
        if hasattr(model, "named_steps") and "preprocessor" in model.named_steps:
            feature_count = len(
                model.named_steps["preprocessor"].get_feature_names_out()
            )
            print(f"Total model features after encoding: {feature_count}")
            break
    else:
        raise RuntimeError("No fitted preprocessing pipeline found.")

    print("Test-set metrics (threshold selected on validation for each model)")
    print("Model | Accuracy | Precision | Recall | F1 | ROC-AUC")
    test_metrics = {}
    for name, probabilities in test_probabilities.items():
        threshold = final_thresholds.get(name, 0.5)
        metrics = classification_metrics(
            test_targets,
            probabilities,
            threshold,
        )
        test_metrics[name] = metrics
        print(
            f"{name} | {metrics['accuracy']:.6f} | "
            f"{metrics['precision']:.6f} | {metrics['recall']:.6f} | "
            f"{metrics['f1']:.6f} | {metrics['roc_auc']:.6f}"
        )

    selected_test_name = (
        selected_name.removesuffix(" (tuned)")
        if selected_name.endswith(" (tuned)")
        else selected_name
    )
    selected_test_probabilities = test_probabilities[selected_test_name]
    selected_predictions = (
        selected_test_probabilities >= selected_threshold
    ).astype(np.uint8)
    print(
        f"Confusion matrix for validation-selected model "
        f"{selected_name} at threshold {selected_threshold:.8f} "
        "(rows=true [0, 1], columns=predicted [0, 1]):"
    )
    print(confusion_matrix(test_targets, selected_predictions, labels=[0, 1]))

    selected_model = (
        tuned_model
        if selected_name.endswith(" (tuned)")
        else pipelines[selected_name]
    )
    selected_model.decision_threshold_ = selected_threshold
    fitted_preprocessor = selected_model.named_steps["preprocessor"]
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model_tmp = MODEL_PATH + ".tmp"
    preprocessor_tmp = PREPROCESSOR_PATH + ".tmp"
    joblib.dump(selected_model, model_tmp)
    joblib.dump(fitted_preprocessor, preprocessor_tmp)
    os.replace(preprocessor_tmp, PREPROCESSOR_PATH)
    os.replace(model_tmp, MODEL_PATH)

    print(f"Saved classification model: {MODEL_PATH}")
    print(f"Saved classification preprocessor: {PREPROCESSOR_PATH}")
    print(f"Final model test ROC-AUC: {test_metrics[selected_test_name]['roc_auc']:.6f}")


if __name__ == "__main__":
    train()
