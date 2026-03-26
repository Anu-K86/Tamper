import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt

class MultimodalDataset(Dataset):
    def __init__(self, image_paths, labels, metadata, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.metadata = metadata
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, self.metadata[idx], self.labels[idx]

class MultimodalFusionModel(nn.Module):
    def __init__(self, num_classes, metadata_dim):
        super(MultimodalFusionModel, self).__init__()
        
        # Image branch (using ResNet18 for faster training)
        resnet = models.resnet18(pretrained=True)
        self.image_features = nn.Sequential(*list(resnet.children())[:-1])
        
        # Metadata branch
        self.metadata_branch = nn.Sequential(
            nn.Linear(metadata_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Fusion and classification
        self.fusion = nn.Sequential(
            nn.Linear(512 + 64, 256),  # 512 from ResNet18 + 64 from metadata
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, image, metadata):
        # Process image
        image_features = self.image_features(image)
        image_features = image_features.view(image_features.size(0), -1)
        
        # Process metadata
        metadata_features = self.metadata_branch(metadata)
        
        # Concatenate features
        combined_features = torch.cat((image_features, metadata_features), dim=1)
        
        # Final classification
        output = self.fusion(combined_features)
        return output

def extract_metadata(image_paths):
    """Extract simple metadata from images"""
    metadata = []
    for img_path in image_paths:
        img = Image.open(img_path)
        # Extract basic image statistics as metadata
        img_array = np.array(img)
        metadata.append([
            img_array.mean(),  # Average intensity
            img_array.std(),   # Standard deviation
            img_array.max(),   # Maximum intensity
            img_array.min(),   # Minimum intensity
            img.size[0],       # Width
            img.size[1]        # Height
        ])
    return np.array(metadata)

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device):
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for images, metadata, labels in train_pbar:
            images = images.to(device)
            metadata = metadata.float().to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images, metadata)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            train_pbar.set_postfix({'loss': running_loss/total, 'acc': 100.*correct/total})
        
        train_loss = running_loss/len(train_loader)
        train_acc = 100.*correct/total
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for images, metadata, labels in val_pbar:
                images = images.to(device)
                metadata = metadata.float().to(device)
                labels = labels.to(device)
                
                outputs = model(images, metadata)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                val_pbar.set_postfix({'loss': val_loss/val_total, 'acc': 100.*val_correct/val_total})
        
        val_loss = val_loss/len(val_loader)
        val_acc = 100.*val_correct/val_total
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
    
    return train_losses, val_losses, train_accs, val_accs

def plot_training_history(train_losses, val_losses, train_accs, val_accs):
    plt.figure(figsize=(12, 5))
    
    # Plot losses
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot accuracies
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Accuracy')
    plt.plot(val_accs, label='Val Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('multimodal_training_history.png')
    plt.close()

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Set dataset path (using smaller dataset)
    data_path = os.path.join('datasets', 'navoneel', 'brain-mri-images-for-brain-tumor-detection', 'versions', '1')
    
    # Data preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    print("Loading dataset...")
    image_paths = []
    labels = []
    
    # Load only a subset of images for faster training
    classes = ['no', 'yes']  # Binary classification for tumor/no tumor
    max_images_per_class = 100  # Limit images per class
    
    for class_idx, class_name in enumerate(classes):
        class_path = os.path.join(data_path, class_name)
        if not os.path.exists(class_path):
            continue
        
        image_files = [f for f in os.listdir(class_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
        image_files = image_files[:max_images_per_class]  # Limit number of images
        
        for img_name in image_files:
            image_paths.append(os.path.join(class_path, img_name))
            labels.append(class_idx)
    
    # Extract metadata
    print("Extracting metadata...")
    metadata = extract_metadata(image_paths)
    
    # Split dataset
    X_train, X_val, y_train, y_val, meta_train, meta_val = train_test_split(
        image_paths, labels, metadata, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Create datasets
    train_dataset = MultimodalDataset(X_train, y_train, meta_train, transform=transform)
    val_dataset = MultimodalDataset(X_val, y_val, meta_val, transform=transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=2)
    
    # Initialize model
    model = MultimodalFusionModel(num_classes=len(classes), metadata_dim=metadata.shape[1])
    model = model.to(device)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Train model
    print("Training model...")
    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, criterion, optimizer, num_epochs=10, device=device
    )
    
    # Plot training history
    print("Generating training history plot...")
    plot_training_history(train_losses, val_losses, train_accs, val_accs)
    print("Plot saved as 'multimodal_training_history.png'")
    
    # Save model
    torch.save(model.state_dict(), 'multimodal_fusion_model.pth')
    print("Model saved as 'multimodal_fusion_model.pth'")

if __name__ == "__main__":
    main() 