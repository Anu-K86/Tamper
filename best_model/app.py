import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
from flask import Flask, request, jsonify, render_template
import time
from datetime import datetime
import cv2

app = Flask(__name__)

# Load the model
def load_model():
    """Load the trained tamper detection model"""
    try:
        # Initialize the model architecture for binary classification (authentic vs tampered)
        model = models.resnet50(pretrained=False)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, 2)  # 2 classes: authentic, tampered
        
        # Load the saved state dict
        if not os.path.exists('best_model.pth'):
            raise FileNotFoundError(
                "Model file 'best_model.pth' not found. Please train the model first using 'python train.py'"
            )
        
        checkpoint = torch.load('best_model.pth', map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print("Model loaded successfully!")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

# Initialize model
try:
    model = load_model()
except Exception as e:
    print(f"Failed to load model: {e}")
    model = None

# Image preprocessing optimized for CT scans
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def detect_tampering_features(image_path):
    """Extract additional tampering detection features from CT scan"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {}
    
    features = {}
    
    # Check for statistical anomalies
    features['mean_intensity'] = float(np.mean(img))
    features['std_intensity'] = float(np.std(img))
    
    # Detect potential copy-move or splicing artifacts
    edges = cv2.Canny(img, 50, 150)
    features['edge_density'] = float(np.sum(edges > 0) / edges.size)
    
    # Check for compression artifacts (often indicative of tampering)
    laplacian_var = cv2.Laplacian(img, cv2.CV_64F).var()
    features['sharpness'] = float(laplacian_var)
    
    return features

def analyze_image(image_path):
    """Analyze CT scan for tampering detection"""
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)
    
    # Get prediction
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        prediction = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][prediction].item()
        
        # Map prediction to class name
        class_names = ['authentic', 'tampered']
        class_name = class_names[prediction]
    
    # Extract additional tampering features
    tampering_features = detect_tampering_features(image_path)
    
    return class_name, confidence, tampering_features

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({
                'error': 'Model not loaded. Please train the model first using: python train.py'
            }), 500
        
        # Get CT scan image
        if 'ctImage' not in request.files:
            return jsonify({'error': 'No CT scan image uploaded'}), 400
        
        file = request.files['ctImage']
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400
        
        # Validate file extension
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.dcm', '.tiff'}
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            return jsonify({'error': 'Invalid file format. Please upload JPG, PNG, DICOM, or TIFF files.'}), 400
        
        # Save image temporarily
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        image_path = f'static/uploads/{timestamp}_{file.filename}'
        os.makedirs('static/uploads', exist_ok=True)
        file.save(image_path)
        
        # Start timing
        start_time = time.time()
        
        # Analyze image for tampering
        prediction, confidence, tampering_features = analyze_image(image_path)
        
        # Calculate analysis time
        analysis_time = round(time.time() - start_time, 2)
        
        # Determine risk level
        if prediction == 'tampered':
            risk_level = 'HIGH' if confidence > 0.8 else 'MEDIUM'
            status = '⚠️ TAMPERED DETECTED'
        else:
            risk_level = 'LOW'
            status = '✓ AUTHENTIC'
        
        # Prepare response
        result = {
            'prediction': prediction,
            'status': status,
            'confidence': confidence,
            'risk_level': risk_level,
            'tampering_features': tampering_features,
            'image_quality': 'Good' if confidence > 0.8 else 'Moderate',
            'analysis_time': analysis_time,
            'recommendation': 'Image appears to be tampered. Manual verification recommended.' if prediction == 'tampered' else 'Image appears authentic with no tampering detected.'
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True) 