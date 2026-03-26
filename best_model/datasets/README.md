# CT Scan Tamper Detection Dataset

## Folder Structure

Place your CT scan images in the following structure:

```
datasets/
  ct_scan_tamper_detection/
    authentic/
      - image1.jpg
      - image2.jpg
      - ...
    tampered/
      - image1.jpg
      - image2.jpg
      - ...
```

## Supported Formats

- JPG/JPEG
- PNG
- TIFF
- DICOM (.dcm)

## Instructions

1. **For authentic CT scans**: Place unmodified, original CT scan images in the `authentic/` folder
2. **For tampered CT scans**: Place manipulated/modified CT scan images in the `tampered/` folder

## Alternative Structure (with Training/Testing split)

If you want to organize with train/test splits:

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

The training script will automatically detect and use either structure.

