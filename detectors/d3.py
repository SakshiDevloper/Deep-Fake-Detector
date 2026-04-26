import sys
print("Python Path:", sys.executable)

import cv2
import torch
import sys
print(sys.executable)

import os
print(os.getcwd())
# ================================================
#   MODULE 1 - IMAGE DEEPFAKE DETECTOR
#   File: detectors/image_detector.py
# ================================================
#
#   HOW IT WORKS (Simple Explanation):
#   1. Load the image
#   2. Find the face in the image using OpenCV
#   3. Crop the face out
#   4. Feed it into our AI model (EfficientNet)
#   5. AI says: REAL or FAKE
#
# ================================================

import cv2                          # For reading images and finding faces
import torch                        # PyTorch - our AI framework
import torch.nn as nn               # Neural network tools
import torchvision.transforms as transforms  # Image preprocessing
import timm                         # Library with pretrained AI models
from PIL import Image               # For handling image files
import numpy as np                  # For math operations
import os                           # For file path operations


# ─────────────────────────────────────────────
# STEP 1: FACE EXTRACTOR
# This function finds the face in an image
# and crops it out for the AI to analyze
# ─────────────────────────────────────────────

def extract_face(image_path, image_size=224):
    """
    Finds and crops the face from an image.
    If no face is found, uses the full image.

    image_path  : path to the image file
    image_size  : output size (224x224 pixels)
    """

    # Load the image using OpenCV
    img_bgr = cv2.imread(image_path)

    if img_bgr is None:
        print(f"[ERROR] Could not load image: {image_path}")
        return None

    # Convert BGR (OpenCV format) to RGB (normal format)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Convert to grayscale for face detection
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Load OpenCV's built-in face detector
    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(face_cascade_path)

    # Detect faces in the image
    faces = face_cascade.detectMultiScale(
        img_gray,
        scaleFactor=1.1,    # How much image size is reduced at each scale
        minNeighbors=5,     # How many neighbors each rectangle should have
        minSize=(30, 30)    # Minimum face size to detect
    )

    if len(faces) > 0:
        # Take the first face found
        x, y, w, h = faces[0]

        # Add some margin around the face (20 pixels)
        margin = 20
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(img_rgb.shape[1], x + w + margin)
        y2 = min(img_rgb.shape[0], y + h + margin)

        # Crop the face region
        face_crop = img_rgb[y1:y2, x1:x2]
        print(f"[INFO] Face detected! Cropping face region...")

    else:
        # No face found - use the full image
        print("[WARNING] No face detected. Using full image.")
        face_crop = img_rgb

    # Convert numpy array to PIL Image
    face_pil = Image.fromarray(face_crop)

    # Resize to 224x224 (required by our AI model)
    face_pil = face_pil.resize((image_size, image_size), Image.BILINEAR)

    return face_pil


# ─────────────────────────────────────────────
# STEP 2: AI MODEL
# EfficientNet-B4 - a powerful image classifier
# We add our own final layer for Real/Fake output
# ─────────────────────────────────────────────

class DeepfakeDetector(nn.Module):
    """
    Our AI model for detecting deepfakes.

    Structure:
    - EfficientNet-B4 backbone (extracts features from image)
    - Custom classifier head (outputs Real or Fake probability)
    """

    def __init__(self):
        super(DeepfakeDetector, self).__init__()

        # Load EfficientNet-B4 with ImageNet pretrained weights
        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=True,
            num_classes=0,
            global_pool="avg"
        )

        # Number of output features from backbone (1792 for B4)
        num_features = self.backbone.num_features

        # Our custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()                # Output: probability between 0 and 1
        )

    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output


# ─────────────────────────────────────────────
# STEP 3: IMAGE PREPROCESSING
# Prepares the image for our AI model
# ─────────────────────────────────────────────

def preprocess_image(pil_image):
    """
    Converts a PIL image into numbers the AI can understand.
    """

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # Add batch dimension → shape becomes [1, 3, 224, 224]
    tensor = transform(pil_image).unsqueeze(0)
    return tensor


# ─────────────────────────────────────────────
# STEP 4: MAIN DETECTION FUNCTION
# ─────────────────────────────────────────────

def detect_image(image_path, model_weights=None, threshold=0.5):
    """
    Detects if an image is real or deepfake.

    image_path    : path to your image
    model_weights : path to trained weights file (optional)
    threshold     : 0.5 means above 50% = FAKE
    """

    if not os.path.exists(image_path):
        print(f"[ERROR] File not found: {image_path}")
        return None

    # Use GPU if available, otherwise CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using: {device.upper()}")

    # Load model
    model = DeepfakeDetector()

    if model_weights and os.path.exists(model_weights):
        model.load_state_dict(torch.load(model_weights, map_location=device))
        print(f"[INFO] Loaded trained weights from: {model_weights}")
    else:
        print("[INFO] Using pretrained ImageNet weights")
        print("[NOTE] Fine-tune on deepfake dataset for accurate results!")

    model.to(device)
    model.eval()

    # Extract face from image
    face_image = extract_face(image_path)
    if face_image is None:
        return None

    # Preprocess image
    input_tensor = preprocess_image(face_image).to(device)

    # Run through AI model
    with torch.no_grad():
        fake_probability = model(input_tensor).item()

    real_probability = 1 - fake_probability

    # Make decision
    if fake_probability >= threshold:
        label = "FAKE"
        confidence = fake_probability * 100
    else:
        label = "REAL"
        confidence = real_probability * 100

    result = {
        "label"           : label,
        "confidence"      : round(confidence, 2),
        "fake_probability": round(fake_probability * 100, 2),
        "real_probability": round(real_probability * 100, 2),
        "image_path"      : image_path
    }

    return result


# ─────────────────────────────────────────────
# STEP 5: PRINT RESULT NICELY
# ─────────────────────────────────────────────

def print_result(result):
    if result is None:
        print("No result to display.")
        return

    print("\n" + "="*45)
    print("       DEEPFAKE DETECTION RESULT")
    print("="*45)
    print(f"  Image      : {result['image_path']}")
    print(f"  Result     : {'FAKE 🚨' if result['label'] == 'FAKE' else 'REAL ✅'}")
    print(f"  Confidence : {result['confidence']}%")
    print("-"*45)
    print(f"  Fake Prob  : {result['fake_probability']}%")
    print(f"  Real Prob  : {result['real_probability']}%")
    print("="*45 + "\n")


# ─────────────────────────────────────────────
# RUN THE DETECTOR
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # 👇 CHANGE THIS to your image path
    IMAGE_PATH =IMAGE_PATH = "C:/Users/ASUS/OneDrive/Desktop/deepfake_detector/detectors/test.jpg"


    # 👇 Leave as None until you train the model
    MODEL_WEIGHTS = None

    print("\n🔍 Starting Deepfake Image Detection...")
    print(f"   Analyzing: {IMAGE_PATH}\n")

    result = detect_image(
        image_path=IMAGE_PATH,
        model_weights=MODEL_WEIGHTS,
        threshold=0.5
    )

    print_result(result)
    