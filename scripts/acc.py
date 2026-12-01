import pandas as pd
import numpy as np
import cv2
from sklearn.metrics import precision_score, recall_score, f1_score
from tqdm import tqdm

# Load the ground truth annotations from _annotations.csv
annotations = pd.read_csv('C:/Users/BHEEMREDDY POOJITHA/Desktop/CertificateForgeryDetection/dataset/test/_annotations.csv')

# Assuming annotations have columns like: filename, width, height, class, xmin, ymin, xmax, ymax
# Group annotations by filename for easy access
annotations_grouped = annotations.groupby('filename')

# Define the function to load an image and the predictions for that image
def load_image_and_annotations(filename):
    # Load the image (this could be changed to match your image loading method)
    image = cv2.imread(f'path/to/your/images/{filename}')
    
    # Get annotations for this specific image
    image_annotations = annotations_grouped.get_group(filename)
    return image, image_annotations

# Function to calculate IoU (Intersection over Union)
def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

# Dummy function to simulate your model's predictions
# Replace with your actual model's prediction function
def model_predict(image):
    # Example: (box format: xmin, ymin, xmax, ymax, confidence)
    return [
        [50, 50, 150, 150, 0.9],  # Example prediction
        [300, 300, 400, 400, 0.85]
    ]

# Function to evaluate the model's predictions
def evaluate_model():
    all_predicted = []
    all_true = []
    
    for filename in tqdm(annotations['filename'].unique()):
        image, image_annotations = load_image_and_annotations(filename)
        
        # Get ground truth bounding boxes
        true_boxes = image_annotations[['xmin', 'ymin', 'xmax', 'ymax']].values
        
        # Get model predictions (this part needs to be replaced by actual predictions from your model)
        predictions = model_predict(image)
        
        # Loop over all predictions
        predicted_labels = []
        true_labels = []
        
        for true_box in true_boxes:
            true_labels.append('true')  # Assuming all boxes are 'true' in your dataset
            
        # Calculate IoU for each prediction
        for pred_box in predictions:
            best_iou = 0
            best_true_box = None
            for true_box in true_boxes:
                iou = calculate_iou(pred_box[:4], true_box)
                if iou > best_iou:
                    best_iou = iou
                    best_true_box = true_box
            
            if best_iou > 0.5:  # Set IoU threshold (e.g., 0.5 for positive match)
                predicted_labels.append('true')
            else:
                predicted_labels.append('false')

        # Append results for precision/recall calculation
        all_predicted.extend(predicted_labels)
        all_true.extend(true_labels)
    
    # Calculate precision, recall, and F1 score
    precision = precision_score(all_true, all_predicted, pos_label='true')
    recall = recall_score(all_true, all_predicted, pos_label='true')
    f1 = f1_score(all_true, all_predicted, pos_label='true')
    
    print(f'Precision: {precision}')
    print(f'Recall: {recall}')
    print(f'F1 Score: {f1}')

# Evaluate the model
evaluate_model()
