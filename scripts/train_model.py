import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

# Load preprocessed data
X_train, y_train = np.load("dataset/X_train.npy"), np.load("dataset/y_train.npy")
X_valid, y_valid = np.load("dataset/X_valid.npy"), np.load("dataset/y_valid.npy")

# Define the model
model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(224, 224, 3)),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")  # Adjust number of classes
])

# Compile model
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# Train model
model.fit(X_train, y_train, epochs=10, validation_data=(X_valid, y_valid))

# Save model
model.save("certificate_forgery_model.h5")
print("Model saved successfully!")
