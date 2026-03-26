"""
Automatic Dataset Organizer for CT Scan Tamper Detection
This script organizes CT scan images into authentic/tampered folders based on filename patterns
"""

import os
import shutil
from pathlib import Path

def organize_images(source_dir='static/uploads', target_dir='datasets/ct_scan_tamper_detection'):
    """
    Organize CT scan images into authentic/tampered folders based on filename patterns
    """
    source_path = Path(source_dir)
    target_authentic = Path(target_dir) / 'authentic'
    target_tampered = Path(target_dir) / 'tampered'
    
    # Create target directories
    target_authentic.mkdir(parents=True, exist_ok=True)
    target_tampered.mkdir(parents=True, exist_ok=True)
    
    if not source_path.exists():
        print(f"Source directory {source_dir} not found!")
        return
    
    # Define patterns for tampered images
    tampered_patterns = [
        'te-', 'te_', 'tamper', 'modified', 'manip', 'fake',
        'glTr', 'meTr'  # Common tampering indicators in filenames
    ]
    
    # Define patterns for authentic images
    authentic_patterns = [
        'n_', 'n-', '_n_', '-n-',  # Normal/No
        'no_', 'no-', '_no', '-no',
        'orig', 'original', 'real', 'genuine',
        '10_no', 'no_tumor', 'normal'
    ]
    
    image_extensions = ['.jpg', '.jpeg', '.png', '.tiff', '.tif', '.dcm']
    moved_files = {'authentic': [], 'tampered': [], 'unknown': []}
    
    print(f"Scanning {source_dir} for CT scan images...")
    print("-" * 60)
    
    for file_path in source_path.iterdir():
        if not file_path.is_file():
            continue
        
        # Check if it's an image file
        if file_path.suffix.lower() not in image_extensions:
            continue
        
        filename_lower = file_path.name.lower()
        
        # Check for tampered patterns
        is_tampered = any(pattern in filename_lower for pattern in tampered_patterns)
        
        # Check for authentic patterns
        is_authentic = any(pattern in filename_lower for pattern in authentic_patterns)
        
        # Decision logic
        if is_tampered and not is_authentic:
            # Move to tampered folder
            dest = target_tampered / file_path.name
            shutil.copy2(file_path, dest)
            moved_files['tampered'].append(file_path.name)
            print(f"✓ Tampered: {file_path.name}")
            
        elif is_authentic:
            # Move to authentic folder
            dest = target_authentic / file_path.name
            shutil.copy2(file_path, dest)
            moved_files['authentic'].append(file_path.name)
            print(f"✓ Authentic: {file_path.name}")
            
        else:
            # Unknown - prompt or use heuristics
            # Check file size - very large files might be original high-res scans
            file_size = file_path.stat().st_size
            if file_size > 5000000:  # > 5MB - likely authentic high-res scan
                dest = target_authentic / file_path.name
                shutil.copy2(file_path, dest)
                moved_files['authentic'].append(file_path.name)
                print(f"✓ Authentic (by size): {file_path.name} ({file_size/1024/1024:.2f} MB)")
            else:
                # Default to authentic for safety (better to have false negatives)
                dest = target_authentic / file_path.name
                shutil.copy2(file_path, dest)
                moved_files['authentic'].append(file_path.name)
                print(f"? Authentic (default): {file_path.name}")
    
    # Summary
    print("-" * 60)
    print("\nOrganization Summary:")
    print(f"  Authentic: {len(moved_files['authentic'])} images")
    print(f"  Tampered: {len(moved_files['tampered'])} images")
    print(f"  Total organized: {len(moved_files['authentic']) + len(moved_files['tampered'])} images")
    print(f"\nTarget location: {target_dir}")
    print("\nFiles have been COPIED (not moved) from source directory.")
    print("Please review the organization and manually adjust if needed.")
    
    return moved_files

def check_existing_datasets():
    """Check for existing dataset folders"""
    possible_paths = [
        'datasets',
        '../datasets',
        '../../datasets',
        './data',
        '../data'
    ]
    
    print("Checking for existing datasets...")
    for path in possible_paths:
        if os.path.exists(path):
            print(f"  Found: {os.path.abspath(path)}")
            # List contents
            try:
                items = os.listdir(path)
                print(f"    Contains: {', '.join(items[:10])}")
            except:
                pass

if __name__ == '__main__':
    print("=" * 60)
    print("CT Scan Tamper Detection - Automatic Dataset Organizer")
    print("=" * 60)
    print()
    
    # Check for existing datasets
    check_existing_datasets()
    print()
    
    # Organize images
    organize_images()
    
    print("\nDone! You can now run 'python train.py' to train the model.")

