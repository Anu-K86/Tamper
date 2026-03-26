# CT Scan Tamper Detection System (and Multimodal Forensics)

This project implements a deep learning model for detecting tampering and manipulation in CT scan images using a ResNet50 architecture. The system can identify various types of image tampering including copy-move attacks, splicing, and other manipulation artifacts.

## Features

- **Binary Classification**: Detects authentic vs tampered CT scan images
- **Advanced Analysis**: Includes statistical anomaly detection and artifact analysis
- **Web Interface**: User-friendly Flask web application for easy image upload and analysis
- **Real-time Detection**: Fast analysis with detailed tampering feature extraction
- **Multimodal (NEW)**: Cross‑modality fusion over CT/MRI/X‑ray with a Transformer and optional synthetic tamper augmentation (see `multimodal/README.md`)

## Dataset

The project requires a CT scan tamper detection dataset with the following structure:

```
datasets/
  ct_scan_tamper_detection/
    authentic/
      image1.jpg
      image2.jpg
      ...
    tampered/
      image1.jpg
      image2.jpg
      ...
```

Or with Training/Testing split:

```
datasets/
  ct_scan_tamper_detection/
    Training/
      authentic/
      tampered/
    Testing/
      authentic/
      tampered/
```

**Supported image formats**: JPG, JPEG, PNG, TIFF, DICOM (.dcm)

## Requirements

Install the required packages using:

```bash
pip install -r requirements.txt
```

Additional dependencies for tamper detection features:
```bash
pip install opencv-python
```

## Project Structure

- `app.py`: Flask web application for CT scan tamper detection
- `train.py`: Training script for the tamper detection model
- `templates/index.html`: Web interface for image upload and results
- `best_model.pth`: Saved model weights (created after training)
- `requirements.txt`: List of required Python packages
- `multimodal/`: Cross‑modality medical image forensics (manifest-based training + DICOM checks)

## Usage

### 1. Prepare Your Dataset

Organize your CT scan images into `authentic` and `tampered` folders as shown in the dataset structure above.

### 2. Train the Model

Run the training script:
```bash
python train.py
```

The script will:
- Load and preprocess CT scan images
- Train a ResNet50 model for binary classification
- Save the best model weights to `best_model.pth` based on validation accuracy

**Note**: Update the `data_path` variable in `train.py` if your dataset is located elsewhere.

### 3. Run the Web Application

Start the Flask application:
```bash
python app.py
```

Navigate to `http://localhost:5000` in your web browser to access the tamper detection interface.

### 4. Analyze CT Scans

1. Upload a CT scan image (JPG, PNG, TIFF, or DICOM format)
2. Click "Analyze CT Scan for Tampering"
3. View the results including:
   - Detection result (Authentic/Tampered)
   - Confidence level
   - Risk assessment
   - Technical analysis features
   - Recommendations

## Model Architecture

- **Base model**: ResNet50 (pretrained on ImageNet)
- **Final layer**: Modified for binary classification (authentic/tampered)
- **Input size**: 224x224 pixels
- **Output**: Binary classification (0: authentic, 1: tampered)
- **Additional features**: Statistical analysis, edge detection, sharpness metrics

## Training Details

- **Optimizer**: Adam
- **Learning rate**: 0.001
- **Loss function**: Cross Entropy Loss
- **Number of epochs**: 20
- **Batch size**: 32
- **Validation split**: 20% of the dataset

## Tampering Detection Features

The system analyzes multiple features to detect tampering:

1. **Statistical Anomalies**: Mean intensity, standard deviation analysis
2. **Edge Detection**: Edge density analysis for copy-move artifacts
3. **Sharpness Metrics**: Laplacian variance for compression artifact detection
4. **Image Quality**: Overall image quality assessment

## Performance

The model's performance is evaluated using:
- Training accuracy
- Validation accuracy
- Loss metrics
- Risk level classification (LOW/MEDIUM/HIGH)

The best model weights are saved based on validation accuracy.

## API Endpoints

- `GET /`: Main web interface
- `POST /analyze`: Analyze uploaded CT scan image

**Response format**:
```json
{
  "prediction": "authentic" | "tampered",
  "status": "✓ AUTHENTIC" | "⚠️ TAMPERED DETECTED",
  "confidence": 0.0-1.0,
  "risk_level": "LOW" | "MEDIUM" | "HIGH",
  "tampering_features": {
    "mean_intensity": float,
    "std_intensity": float,
    "edge_density": float,
    "sharpness": float
  },
  "image_quality": "Good" | "Moderate",
  "analysis_time": float,
  "recommendation": string
}
```

## Notes

- The model works best with high-quality CT scan images
- DICOM format support requires additional preprocessing
- Results should be verified by medical imaging experts for critical applications
- The system is designed for CT scans specifically; results may vary with other imaging modalities

## Multimodal quickstart (CT/MRI/X-ray)

See `multimodal/README.md`.

## License

This project is for research and educational purposes. 