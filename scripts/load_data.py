import pandas as pd
import os

# Function to load annotations
def load_annotations(folder):
    csv_path = os.path.join(folder, "_annotations.csv")
    df = pd.read_csv(csv_path)
    df["filepath"] = df["filename"].apply(lambda x: os.path.join(folder, x))
    return df

# Load Train, Test, Valid data
train_df = load_annotations("dataset/train")
test_df = load_annotations("dataset/test")
valid_df = load_annotations("dataset/valid")

print("Train dataset:\n", train_df.head())
print("Test dataset:\n", test_df.head())
