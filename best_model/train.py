import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from tqdm import tqdm

class CTTamperDataset(Dataset):
    """Dataset class for CT scan tamper detection"""
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:  
            image = self.transform(image)
            
        return image, label

def load_dataset(data_path):
    """Load CT scan dataset for tamper detection
    Expected structure:
    data_path/
        authentic/
            image1.jpg
            image2.jpg
            ...
        tampered/
            image1.jpg
            image2.jpg
            ...
    Or:
    data_path/
        Training/
            authentic/
            tampered/
        Testing/
            authentic/
            tampered/
    """
    # Define class names for tamper detection
    classes = ['authentic', 'tampered']
    
    # Get all image paths and labels
    image_paths = []
    labels = []
    
    # Check if dataset has Training/Testing split or direct class folders
    if os.path.exists(os.path.join(data_path, 'Training')):
        # Dataset with Training/Testing split
        for class_idx, class_name in enumerate(classes):
            for split in ['Training', 'Testing']:
                class_path = os.path.join(data_path, split, class_name)
                if not os.path.exists(class_path):
                    print(f"Warning: Class directory {class_path} not found")
                    continue
                    
                for img_name in os.listdir(class_path):
                    if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.tiff', '.tif', '.dcm')):
                        image_paths.append(os.path.join(class_path, img_name))
                        labels.append(class_idx)
    else:
        # Direct class folders structure
        for class_idx, class_name in enumerate(classes):
            class_path = os.path.join(data_path, class_name)
            if not os.path.exists(class_path):
                print(f"Warning: Class directory {class_path} not found")
                continue
                
            for img_name in os.listdir(class_path):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.tiff', '.tif', '.dcm')):
                    image_paths.append(os.path.join(class_path, img_name))
                    labels.append(class_idx)
    
    if len(image_paths) == 0:
        raise ValueError("No images found in the dataset. Please check the dataset path and structure.")
    
    print(f"Total CT scan images found: {len(image_paths)}")
    for class_idx, class_name in enumerate(classes):
        class_count = labels.count(class_idx)
        print(f"{class_name}: {class_count} images")
        
    return image_paths, labels, len(classes)

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device):
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for images, labels in train_pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            train_pbar.set_postfix({'loss': running_loss/total, 'acc': 100.*correct/total})
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for images, labels in val_pbar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                val_pbar.set_postfix({'loss': val_loss/val_total, 'acc': 100.*val_correct/val_total})
        
        val_acc = 100.*val_correct/val_total
        
        # Calculate per-class accuracy for validation
        val_class_correct = [0, 0]
        val_class_total = [0, 0]
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                for i in range(labels.size(0)):
                    label = labels[i].item()
                    val_class_total[label] += 1
                    if predicted[i].item() == label:
                        val_class_correct[label] += 1
        
        authentic_acc = 100.*val_class_correct[0]/val_class_total[0] if val_class_total[0] > 0 else 0
        tampered_acc = 100.*val_class_correct[1]/val_class_total[1] if val_class_total[1] > 0 else 0
        
        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        print(f'Train Loss: {running_loss/len(train_loader):.4f}, Train Acc: {100.*correct/total:.2f}%')
        print(f'Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.2f}%')
        print(f'  - Authentic Accuracy: {authentic_acc:.2f}% ({val_class_correct[0]}/{val_class_total[0]})')
        print(f'  - Tampered Accuracy: {tampered_acc:.2f}% ({val_class_correct[1]}/{val_class_total[1]})')
        
        # Save best model based on tampered class accuracy (more important for this task)
        # Use a combination: high overall accuracy AND good tampered detection
        combined_score = (val_acc * 0.3) + (tampered_acc * 0.7)
        best_combined_score = (best_val_acc * 0.3) + (tampered_acc * 0.7)
        
        if val_acc > best_val_acc or (val_acc >= best_val_acc - 5 and tampered_acc > 50):
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_names': ['authentic', 'tampered'],
                'num_classes': 2,
                'authentic_acc': authentic_acc,
                'tampered_acc': tampered_acc
            }, 'best_model.pth')
            print(f'✓ Best model saved! Val Acc: {val_acc:.2f}%, Tampered Acc: {tampered_acc:.2f}%')

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    if device.type == 'cpu':
        print("Warning: CUDA is not available. Training will be slower on CPU.")
        print("To use GPU, please ensure:")
        print("1. You have a CUDA-capable GPU")
        print("2. CUDA toolkit is installed")
        print("3. PyTorch is installed with CUDA support")
        print("You can install PyTorch with CUDA using:")
        print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    
    # Set dataset path for CT scan tamper detection
    # Update this path to point to your CT scan tamper detection dataset
    data_path = os.path.join('datasets', 'ct_scan_tamper_detection')
    
    # If default path doesn't exist, try alternative structure
    if not os.path.exists(data_path):
        data_path = 'datasets/ct_tamper'  # Alternative path
        if not os.path.exists(data_path):
            print("Warning: Default dataset path not found.")
            print("Please ensure your dataset is structured as:")
            print("  datasets/ct_scan_tamper_detection/")
            print("    authentic/")
            print("      image1.jpg")
            print("      ...")
            print("    tampered/")
            print("      image1.jpg")
            print("      ...")
            print("Or update the data_path variable in train.py")
            data_path = input("Enter the path to your dataset (or press Enter to use default): ").strip()
            if not data_path:
                data_path = os.path.join('datasets', 'ct_scan_tamper_detection')
    
    print(f"Using dataset from: {data_path}")
    
    # Data preprocessing optimized for CT scans with augmentation for training
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    image_paths, labels, num_classes = load_dataset(data_path)
    
    # Calculate class weights to handle imbalance
    class_counts = Counter(labels)
    total_samples = len(labels)
    class_weights = [total_samples / (num_classes * count) for count in class_counts.values()]
    class_weights_tensor = torch.FloatTensor(class_weights).to(device)
    print(f"\nClass distribution: {dict(class_counts)}")
    print(f"Class weights: {class_weights}")
    
    # Split dataset
    X_train, X_val, y_train, y_val = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Print split distribution
    train_counts = Counter(y_train)
    val_counts = Counter(y_val)
    print(f"\nTraining set distribution: {dict(train_counts)}")
    print(f"Validation set distribution: {dict(val_counts)}")
    
    # Create datasets with different transforms
    train_dataset = CTTamperDataset(X_train, y_train, transform=train_transform)
    val_dataset = CTTamperDataset(X_val, y_val, transform=val_transform)
    
    # Create weighted sampler to balance classes during training
    sample_weights = [class_weights[label] for label in y_train]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=2)
    
    # Load pretrained ResNet model
    model = models.resnet50(pretrained=True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)  # 2 classes: authentic, tampered
    model = model.to(device)
    
    # Define loss function with class weights to handle imbalance
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)  # Lower learning rate for better convergence
    
    # Train the model
    num_epochs = 30  # More epochs for better learning
    print(f"\nStarting training for {num_epochs} epochs...")
    print(f"Model: ResNet50 for CT Scan Tamper Detection")
    print(f"Classes: Authentic (0), Tampered (1)")
    print(f"Using weighted loss and balanced sampling to handle class imbalance")
    train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device)
    print("\nTraining completed! Best model saved as 'best_model.pth'")

if __name__ == '__main__':
    main() 