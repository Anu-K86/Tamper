import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch
from torchvision import transforms
from tqdm import tqdm

def load_and_preprocess_data(data_path):
    # Define class names
    classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
    
    # Get all image paths and labels
    image_paths = []
    labels = []
    
    # Add images from each class
    for class_idx, class_name in enumerate(classes):
        for split in ['Training', 'Testing']:
            class_path = os.path.join(data_path, split, class_name)
            if not os.path.exists(class_path):
                print(f"Warning: Class directory {class_path} not found")
                continue
                
            for img_name in os.listdir(class_path):
                if img_name.endswith(('.jpg', '.jpeg', '.png')):
                    image_paths.append(os.path.join(class_path, img_name))
                    labels.append(class_idx)
    
    return image_paths, labels, classes

def extract_features(image_paths, transform):
    features = []
    for img_path in tqdm(image_paths, desc="Extracting features"):
        image = Image.open(img_path).convert('RGB')
        image = transform(image)
        # Flatten the image tensor
        features.append(image.numpy().flatten())
    return np.array(features)

def train_random_forest(X_train, y_train, X_val, y_val):
    # Initialize Random Forest with different numbers of trees
    n_estimators_list = [10, 50, 100, 200, 500]
    results = []
    
    for n_estimators in n_estimators_list:
        print(f"\nTraining Random Forest with {n_estimators} trees...")
        rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        rf.fit(X_train, y_train)
        
        # Make predictions
        y_pred = rf.predict(X_val)
        
        # Calculate metrics
        accuracy = accuracy_score(y_val, y_pred)
        precision = precision_score(y_val, y_pred, average='weighted')
        recall = recall_score(y_val, y_pred, average='weighted')
        f1 = f1_score(y_val, y_pred, average='weighted')
        
        results.append({
            'n_estimators': n_estimators,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        })
        
        print(f"Metrics for {n_estimators} trees:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
    
    return results

def plot_performance_comparison(results):
    # Create a DataFrame from results
    df = pd.DataFrame(results)
    
    # Create the performance comparison plot
    plt.figure(figsize=(12, 6))
    plt.plot(df['n_estimators'], df['accuracy'], marker='o', label='Accuracy')
    plt.plot(df['n_estimators'], df['precision'], marker='s', label='Precision')
    plt.plot(df['n_estimators'], df['recall'], marker='^', label='Recall')
    plt.plot(df['n_estimators'], df['f1'], marker='d', label='F1 Score')
    
    plt.title('Random Forest Performance Comparison')
    plt.xlabel('Number of Trees')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    
    # Save the plot
    plt.savefig('random_forest_performance.png')
    plt.close()

def main():
    # Set dataset path
    data_path = os.path.join('datasets', 'sartajbhuvaji', 'brain-tumor-classification-mri')
    
    # Data preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    print("Loading dataset...")
    image_paths, labels, classes = load_and_preprocess_data(data_path)
    
    # Extract features
    print("Extracting features...")
    features = extract_features(image_paths, transform)
    
    # Split dataset
    X_train, X_val, y_train, y_val = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Train Random Forest and get results
    print("Training Random Forest models...")
    results = train_random_forest(X_train, y_train, X_val, y_val)
    
    # Plot performance comparison
    print("Generating performance comparison plot...")
    plot_performance_comparison(results)
    print("Plot saved as 'random_forest_performance.png'")

if __name__ == "__main__":
    main() 