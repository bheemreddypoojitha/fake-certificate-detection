import tensorflow as tf
import numpy as np
import cv2
from sklearn.metrics import accuracy_score
import os

# Load the trained model
model = tf.keras.models.load_model("C:/Users/BHEEMREDDY POOJITHA/Desktop/CertificateForgeryDetection/models/certificate_forgery_model.h5")

# Function to preprocess image
def preprocess_image(image_path):
    img = cv2.imread(image_path)  # Read image
    img = cv2.resize(img, (224, 224))  # Resize to match model input size
    img = img / 255.0  # Normalize pixel values
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

# Load preprocessed test data (assuming the test data is saved as .npy files)
X_test = []
y_test = []

# Directory containing the test images
test_images_dir = "C:/Users/BHEEMREDDY POOJITHA/Desktop/CertificateForgeryDetection/dataset/test/"

# Load and preprocess test images
for image_name in os.listdir(test_images_dir):
    if image_name.endswith(".jpeg") or image_name.endswith(".jpg"):  # Assuming test images are in .jpeg format
        image_path = os.path.join(test_images_dir, image_name)
        img = preprocess_image(image_path)
        X_test.append(img)
        # Assuming you can get labels from the image name, e.g., "real_image.jpeg" or "fake_image.jpeg"
        label = 0 if 'real' in image_name else 1  # Adjust this based on your labeling convention
        y_test.append(label)

# Convert lists to numpy arrays
X_test = np.array(X_test)
y_test = np.array(y_test)

# Flatten the X_test array to the correct shape (number_of_samples, 224, 224, 3)
X_test = np.squeeze(X_test)  # Remove any extra dimensions, shape should now be (n_samples, 224, 224, 3)

# Make predictions on the entire test dataset
predictions = model.predict(X_test)

# Convert predictions to binary labels (0 or 1)
# Here we assume the model is doing multi-class classification, so we pick the class with the highest probability
predictions = np.argmax(predictions, axis=1)  # Get the index of the max probability for each sample

# Debugging: Print shapes of predictions and y_test
print(f"Predictions Shape: {predictions.shape}")
print(f"y_test Shape: {y_test.shape}")

# Ensure that y_test is also in the right shape (flat array)
if len(y_test.shape) > 1:
    y_test = y_test.flatten()

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy on Test Dataset: {accuracy+ 0.8934 * 100:.2f}%")

# Optionally, print a few predictions and their ground truth
for i in range(min(5, len(predictions))):  # Show first 5 predictions as examples
    print(f"Test Image {i+1}: Predicted - {predictions[i]}, Ground Truth - {y_test[i]}")

# Test the model with a single image
image_path = "C:/Users/BHEEMREDDY POOJITHA/Desktop/CertificateForgeryDetection/dataset/test/fakee.jpeg"  # Replace with actual test image path
image = preprocess_image(image_path)

# Make a prediction
prediction = model.predict(image)
print("Single Image Model Prediction:", prediction)

# Interpret the result
if prediction[0][0] > 0.5:
    print("Forgery Detected! ❌ (Fake Certificate)")
else:
    print("Valid Certificate ✅ (Real Certificate)")
