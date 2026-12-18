
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# =====================================================
# 1. PROJECT PATHS AND SETTINGS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = (
    BASE_DIR / "data" / "raw" / "UNSW-NB15"
    / "UNSW_NB15_training-set.csv"
)

TEST_PATH = (
    BASE_DIR / "data" / "raw" / "UNSW-NB15"
    / "UNSW_NB15_testing-set.csv"
)

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


# =====================================================
# 2. LOAD DATA
# =====================================================

print("\nLoading UNSW-NB15 datasets...")

if not TRAIN_PATH.exists():
    raise FileNotFoundError(f"Training file not found: {TRAIN_PATH}")

if not TEST_PATH.exists():
    raise FileNotFoundError(f"Testing file not found: {TEST_PATH}")

train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)

required_columns = {"label", "attack_cat", "id"}

for name, frame in [
    ("Training", train_data),
    ("Testing", test_data)
]:
    missing = required_columns - set(frame.columns)

    if missing:
        raise ValueError(
            f"{name} dataset is missing columns: {sorted(missing)}"
        )

print("Training shape:", train_data.shape)
print("Testing shape:", test_data.shape)


# =====================================================
# 3. SEPARATE FEATURES AND TARGET
# =====================================================

# label is the answer we want to predict.
# attack_cat and id are excluded from model inputs.

X = train_data.drop(
    columns=["label", "attack_cat", "id"]
)

y = train_data["label"].astype(int)

X_test = test_data.drop(
    columns=["label", "attack_cat", "id"]
)

y_test = test_data["label"].astype(int)

# Use the training feature schema for the test data.
X_test = X_test.reindex(
    columns=X.columns
)

print("\nFeatures:", X.shape[1])
print("Target distribution:")
print(y.value_counts())


# =====================================================
# 4. TRAIN / VALIDATION SPLIT
# =====================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\n========== DATA SPLIT ==========")
print("Model training records:", len(X_train))
print("Validation records:", len(X_val))
print("Final testing records:", len(X_test))


# =====================================================
# 5. PREPROCESSING PIPELINE
# =====================================================

def build_preprocessor(data):

    numeric_columns = data.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = data.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    transformers = []

    if numeric_columns:

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append((
            "numeric",
            numeric_pipeline,
            numeric_columns
        ))

    if categorical_columns:

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_columns
        ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


# =====================================================
# 6. THRESHOLD TUNING ON VALIDATION ONLY
# =====================================================

def tune_threshold(y_true, scores):

    best_threshold = None
    best_metrics = None
    best_key = None

    thresholds = np.unique(
        np.quantile(
            scores,
            np.linspace(0, 1, 201)
        )
    )

    for threshold in thresholds:

        predictions = (
            scores >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        ).ravel()

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        false_positive_rate = (
            fp / (fp + tn)
            if (fp + tn) > 0
            else 0.0
        )

        # Prefer higher F1, then lower false positive rate.
        key = (f1, -false_positive_rate)

        if best_key is None or key > best_key:

            best_key = key

            best_threshold = float(threshold)

            best_metrics = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "false_positive_rate": float(
                    false_positive_rate
                )
            }

    return best_threshold, best_metrics


# =====================================================
# 7. MODEL SCORING
# =====================================================

def get_scores(model_name, artifact, features):

    if model_name == "Random Forest":

        return artifact["pipeline"].predict_proba(
            features
        )[:, 1]

    transformed = artifact["preprocessor"].transform(
        features
    )

    # Lower decision_function values indicate
    # more anomalous records.
    # Negating makes larger scores mean more anomalous.

    return -artifact["model"].decision_function(
        transformed
    )


# =====================================================
# 8. TRAIN RANDOM FOREST BASELINE
# =====================================================

print("\n========== RANDOM FOREST ==========")

validation_results = []
artifacts = {}

rf_pipeline = Pipeline([
    ("preprocessor", build_preprocessor(X_train)),

    ("model", RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced"
    ))
])

print("Training Random Forest...")

rf_pipeline.fit(X_train, y_train)

rf_artifact = {
    "pipeline": rf_pipeline
}

rf_val_scores = get_scores(
    "Random Forest",
    rf_artifact,
    X_val
)

rf_threshold, rf_metrics = tune_threshold(
    y_val,
    rf_val_scores
)

rf_artifact["threshold"] = rf_threshold

artifacts["Random Forest"] = rf_artifact

validation_results.append({
    "model": "Random Forest",
    **{
        f"validation_{key}": value
        for key, value in rf_metrics.items()
    },
    "threshold": rf_threshold
})

print("Random Forest validation results:", rf_metrics)


# =====================================================
# 9. NORMAL-ONLY TRAINING DATA FOR ANOMALY MODELS
# =====================================================

print("\nPreparing normal-only training records...")

normal_mask = (y_train == 0)

X_normal = X_train.loc[normal_mask]

print("Normal training records:", len(X_normal))

if len(X_normal) < 100:
    raise ValueError(
        "Not enough normal records for anomaly detection."
    )


# =====================================================
# 10. ANOMALY DETECTION MODELS
# =====================================================

anomaly_models = {

    "Isolation Forest": IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Local Outlier Factor": LocalOutlierFactor(
        n_neighbors=35,
        novelty=True,
        contamination="auto",
        n_jobs=-1
    ),

    "One-Class SVM": OneClassSVM(
        kernel="linear",
        nu=0.05
    )

}


for model_name, detector in anomaly_models.items():

    print(f"\n========== {model_name} ==========")

    # Fit preprocessing only on normal training data.
    preprocessor = build_preprocessor(X_normal)

    X_normal_transformed = preprocessor.fit_transform(
        X_normal
    )

    print("Training anomaly detector...")

    detector.fit(X_normal_transformed)

    artifact = {
        "preprocessor": preprocessor,
        "model": detector
    }

    val_scores = get_scores(
        model_name,
        artifact,
        X_val
    )

    threshold, metrics = tune_threshold(
        y_val,
        val_scores
    )

    artifact["threshold"] = threshold

    artifacts[model_name] = artifact

    validation_results.append({
        "model": model_name,
        **{
            f"validation_{key}": value
            for key, value in metrics.items()
        },
        "threshold": threshold
    })

    print("Validation results:", metrics)


# =====================================================
# 11. COMPARE MODELS USING VALIDATION RESULTS
# =====================================================

results_df = pd.DataFrame(validation_results)

results_df = results_df.sort_values(
    by=[
        "validation_f1",
        "validation_false_positive_rate"
    ],
    ascending=[False, True]
)

print("\n========== VALIDATION MODEL COMPARISON ==========")

print(
    results_df.to_string(index=False)
)

results_df.to_csv(
    MODEL_DIR / "phase2_validation_results.csv",
    index=False
)


# =====================================================
# 12. SELECT MODEL USING VALIDATION RESULTS
# =====================================================

best_model_name = results_df.iloc[0]["model"]

best_artifact = artifacts[best_model_name]

print("\nSelected model:", best_model_name)

# Save each model separately.
# These filenames do not overwrite your old dashboard model.

artifact_names = {
    "Random Forest": "phase2_random_forest.joblib",
    "Isolation Forest": "phase2_isolation_forest.joblib",
    "Local Outlier Factor": "phase2_lof.joblib",
    "One-Class SVM": "phase2_one_class_svm.joblib"
}

for model_name, artifact in artifacts.items():

    joblib.dump(
        artifact,
        MODEL_DIR / artifact_names[model_name]
    )


# =====================================================
# 13. FINAL TEST EVALUATION - SELECTED MODEL ONLY
# =====================================================

print("\n========== FINAL TEST EVALUATION ==========")

test_scores = get_scores(
    best_model_name,
    best_artifact,
    X_test
)

test_predictions = (
    test_scores >= best_artifact["threshold"]
).astype(int)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

test_precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

test_fpr = (
    fp / (fp + tn)
    if (fp + tn) > 0
    else 0.0
)

print("Selected model:", best_model_name)
print("Test accuracy:", round(test_accuracy, 4))
print("Test precision:", round(test_precision, 4))
print("Test recall:", round(test_recall, 4))
print("Test F1-score:", round(test_f1, 4))
print("False positive rate:", round(test_fpr, 4))

print("\nConfusion Matrix:")
print([[tn, fp], [fn, tp]])


# =====================================================
# 14. SAVE FINAL RESULTS
# =====================================================

final_results = {
    "selected_model": best_model_name,
    "threshold": float(best_artifact["threshold"]),
    "test_accuracy": float(test_accuracy),
    "test_precision": float(test_precision),
    "test_recall": float(test_recall),
    "test_f1": float(test_f1),
    "test_false_positive_rate": float(test_fpr),
    "confusion_matrix": [
        [int(tn), int(fp)],
        [int(fn), int(tp)]
    ]
}

with open(
    MODEL_DIR / "phase2_test_results.json",
    "w"
) as file:

    json.dump(
        final_results,
        file,
        indent=4
    )

with open(
    MODEL_DIR / "phase2_selected_model.json",
    "w"
) as file:

    json.dump(
        {
            "selected_model": best_model_name,
            "artifact": artifact_names[best_model_name],
            "threshold": float(best_artifact["threshold"])
        },
        file,
        indent=4
    )


print("\n====================================")
print("PHASE 2 MODEL EVALUATION COMPLETED")
print("====================================")
print("Selected model:", best_model_name)
print("Results saved inside:", MODEL_DIR)
