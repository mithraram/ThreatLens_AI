
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "raw" / "UNSW-NB15" / "UNSW_NB15_training-set.csv"
TEST_PATH = BASE_DIR / "data" / "raw" / "UNSW-NB15" / "UNSW_NB15_testing-set.csv"

train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)

X_train = train_data.drop(columns=["label", "attack_cat", "id"])
y_train = train_data["label"]

X_test = test_data.drop(columns=["label", "attack_cat", "id"])
y_test = test_data["label"]

X_train = pd.get_dummies(X_train, drop_first=True)
X_test = pd.get_dummies(X_test, drop_first=True)

X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

print("Training Logistic Regression...")

log_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)

print("\nLogistic Regression Results")
print("Accuracy:", round(accuracy_score(y_test, log_pred) * 100, 2), "%")
print("Attack F1-score:", round(f1_score(y_test, log_pred, pos_label=1), 3))

print("\nRandom Forest Results")
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, rf_pred) * 100, 2), "%")
print("Attack F1-score:", round(f1_score(y_test, rf_pred, pos_label=1), 3))

print("\nModel comparison completed!")
