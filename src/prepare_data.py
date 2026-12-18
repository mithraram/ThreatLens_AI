
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "raw" / "UNSW-NB15" / "UNSW_NB15_training-set.csv"
TEST_PATH = BASE_DIR / "data" / "raw" / "UNSW-NB15" / "UNSW_NB15_testing-set.csv"

print("Loading UNSW-NB15 datasets...")

train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)

print("\n========== TRAINING DATA ==========")
print("Rows and columns:", train_data.shape)
print("Columns:", train_data.columns.tolist())

print("\n========== TESTING DATA ==========")
print("Rows and columns:", test_data.shape)

print("\n========== MISSING VALUES ==========")
print(train_data.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print("Training duplicates:", train_data.duplicated().sum())
print("Testing duplicates:", test_data.duplicated().sum())

print("\nDataset inspection completed!")
print("\n========== TRAFFIC LABEL DISTRIBUTION ==========")

print(train_data["label"].value_counts())

print("\n========== ATTACK CATEGORY DISTRIBUTION ==========")

print(train_data["attack_cat"].value_counts())
