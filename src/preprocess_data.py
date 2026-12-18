
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "raw" / "UNSW-NB15" / "UNSW_NB15_training-set.csv"
TEST_PATH = BASE_DIR / "data" / "raw" / "UNSW-NB15" / "UNSW_NB15_testing-set.csv"

print("Loading datasets...")

train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)

# Separate features and target
X_train = train_data.drop(columns=["label", "attack_cat", "id"])
y_train = train_data["label"]

X_test = test_data.drop(columns=["label", "attack_cat", "id"])
y_test = test_data["label"]

# Convert categorical columns into numerical values
X_train = pd.get_dummies(X_train, drop_first=True)
X_test = pd.get_dummies(X_test, drop_first=True)

# Align testing features with training features
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

print("\n========== FINAL DATASET SHAPES ==========")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)

print("\nPreprocessing completed!")
