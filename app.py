import os
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, send_from_directory

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
PROCESSED_FOLDER = "static/processed"
MODEL_PATH = "models/certificate_forgery_model.h5"

# Ensure folders exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Function to preprocess image for model
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))  # Resize to model input size
    img = img / 255.0  # Normalize
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

# ** New IR, UV, and Visible Light Enhancement Functions **
def enhance_ir(image):
    """ Simulates an Infrared (IR) effect by enhancing the red channel """
    r_channel = image[:, :, 2]  # Extract the red channel
    ir_image = cv2.equalizeHist(r_channel)  # Enhance the red channel
    return cv2.applyColorMap(ir_image, cv2.COLORMAP_JET)  # Apply a colormap

def enhance_uv(image):
    """ Simulates an Ultraviolet (UV) effect by enhancing the blue channel """
    b_channel = image[:, :, 0]  # Extract the blue channel
    uv_image = cv2.equalizeHist(b_channel)  # Enhance the blue channel
    return cv2.applyColorMap(uv_image, cv2.COLORMAP_OCEAN)  # Apply a colormap

def enhance_visible_light(image):
    """ Enhances visible light details by increasing contrast """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)  # Convert to LAB color space
    l, a, b = cv2.split(lab)
    l = cv2.equalizeHist(l)  # Enhance the L channel (lightness)
    enhanced_image = cv2.merge([l, a, b])
    return cv2.cvtColor(enhanced_image, cv2.COLOR_LAB2BGR)  # Convert back to BGR

# Function to process image for security features
def process_image(image_path):
    img = cv2.imread(image_path)

    # Edge Detection
    edges = cv2.Canny(img, 100, 200)
    edge_path = os.path.join(PROCESSED_FOLDER, "edges.jpg")
    cv2.imwrite(edge_path, edges)

    # IR Enhancement
    ir_img = enhance_ir(img)
    ir_path = os.path.join(PROCESSED_FOLDER, "ir.jpg")
    cv2.imwrite(ir_path, ir_img)

    # UV Enhancement
    uv_img = enhance_uv(img)
    uv_path = os.path.join(PROCESSED_FOLDER, "uv.jpg")
    cv2.imwrite(uv_path, uv_img)

    # Visible Light Enhancement
    visible_img = enhance_visible_light(img)
    visible_path = os.path.join(PROCESSED_FOLDER, "visible.jpg")
    cv2.imwrite(visible_path, visible_img)

    # Hologram Detection (Using Laplacian Variance)
    hologram = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    hologram_path = os.path.join(PROCESSED_FOLDER, "hologram.jpg")
    cv2.imwrite(hologram_path, img if hologram > 50 else edges)

    # Microtext Enhancement (Sharpening)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    microtext = cv2.filter2D(img, -1, kernel)
    microtext_path = os.path.join(PROCESSED_FOLDER, "microtext.jpg")
    cv2.imwrite(microtext_path, microtext)

    return edge_path, ir_path, uv_path, visible_path, hologram_path, microtext_path

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        if "file" not in request.files:
            return "No file uploaded", 400
        
        file = request.files["file"]
        if file.filename == "":
            return "No file selected", 400
        
        if file:
            file_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(file_path)

            # Process image
            edge_img, ir_img, uv_img, visible_img, hologram_img, microtext_img = process_image(file_path)

            # Run forgery detection
            img_input = preprocess_image(file_path)
            prediction = model.predict(img_input)

            # Interpret result
            if prediction[0][0] > 0.5:
                result = "Forgery Detected ❌ (Fake Certificate)"
            else:
                result = "Valid Certificate ✅ (Real Certificate)"

            return render_template("index.html", 
                                   uploaded_image=file_path, 
                                   edge_image=edge_img, 
                                   ir_image=ir_img, 
                                   uv_image=uv_img, 
                                   visible_image=visible_img, 
                                   hologram_image=hologram_img, 
                                   microtext_image=microtext_img, 
                                   result=result)
    
    return render_template("index.html", result=result)

@app.route("/static/<path:filename>")
def serve_static(filename):
    return send_from_directory("static", filename)

if __name__ == "__main__":
    app.run(debug=True)
