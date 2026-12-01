import cv2
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

def preprocess_image(image_path):
    image = cv2.imread(image_path)
    image = cv2.resize(image, (224, 224))  # Resize for model input
    image = image / 255.0  # Normalize
    return image

def load_dataset(folder):
    df = pd.read_csv(os.path.join(folder, "_annotations.csv"))
    images = []
    labels = []

    for _, row in df.iterrows():
        img_path = os.path.join(folder, row["filename"])
        if os.path.exists(img_path):  # Ensure image exists
            img = preprocess_image(img_path)
            images.append(img)
            labels.append(row["class"])  # Collect labels
        else:
            print(f"Warning: Image {img_path} not found!")

    return np.array(images), np.array(labels)

# Load datasets
X_train, y_train = load_dataset("dataset/train")
X_test, y_test = load_dataset("dataset/test")
X_valid, y_valid = load_dataset("dataset/valid")

# Convert labels to numerical format
encoder = LabelEncoder()
y_train = encoder.fit_transform(y_train)
y_test = encoder.transform(y_test)
y_valid = encoder.transform(y_valid)

# Save encoder for future decoding
np.save("dataset/label_encoder.npy", encoder.classes_)

# Save preprocessed datasets
np.save("dataset/X_train.npy", X_train)
np.save("dataset/y_train.npy", y_train)
np.save("dataset/X_test.npy", X_test)
np.save("dataset/y_test.npy", y_test)
np.save("dataset/X_valid.npy", X_valid)
np.save("dataset/y_valid.npy", y_valid)

print(f"✅ Data preprocessed and saved! Shapes:")
print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"X_test: {X_test.shape}, y_test: {y_test.shape}")
print(f"X_valid: {X_valid.shape}, y_valid: {y_valid.shape}")
