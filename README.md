# Melanoma Cancer Dataset - Data Pipeline

This repository contains comprehensive code for cleaning, preprocessing, splitting, and visualizing the melanoma cancer image dataset.

## Dataset Structure

The dataset is organized as follows:
```
melanoma_cancer_dataset/
├── train/
│   ├── benign/      (5000 images)
│   └── malignant/   (4605 images)
└── test/
    ├── benign/      (500 images)
    └── malignant/   (500 images)
```

## Files Description

1. **`melanoma_data_pipeline.ipynb`** - Jupyter notebook with interactive data pipeline
2. **`melanoma_data_pipeline.py`** - Python script version of the pipeline
3. **`requirements.txt`** - Required Python packages

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Jupyter Notebook (Recommended for Exploration)

1. Start Jupyter Notebook:
```bash
jupyter notebook
```

2. Open `melanoma_data_pipeline.ipynb` and run the cells sequentially.

### Option 2: Python Script

Run the script directly:
```bash
python melanoma_data_pipeline.py
```

This will:
- Clean the dataset
- Split into train/val/test sets
- Generate summary report
- Create visualizations in the `visualizations/` directory

## Features

### 1. Data Cleaning
- Validates image files (checks for corruption)
- Detects duplicate images using MD5 hashing
- Collects image metadata (dimensions, file size, color mode)
- **Memory-optimized**: Closes images immediately after processing

### 2. Data Preprocessing
- Image loading and resizing
- Normalization (standard, z-score, min-max)
- Data augmentation (flips, rotations, brightness, contrast)
- **Batch processing with generators** (memory-efficient for large datasets)
- **Memory-efficient data types** (uint8 when possible, float32 only when needed)

### 3. Data Splitting
- Maintains existing train/test splits
- Creates validation set from training data
- Stratified splitting to maintain class distribution
- Option to create new splits from scratch

### 4. Data Visualization
- Class distribution plots
- Image dimension statistics
- File size distributions
- Sample image displays
- Side-by-side class comparisons
- **Memory-efficient**: Closes images and figures after use

## Memory Optimization Features

This pipeline is optimized to minimize RAM usage:

1. **Generator-based batch processing**: Process images in batches instead of loading all at once
2. **Immediate cleanup**: Images are closed immediately after processing
3. **Efficient data types**: Uses uint8 for images, float32 only when needed
4. **Garbage collection**: Automatic memory cleanup between operations
5. **DataFrame optimization**: Optimizes column dtypes to reduce memory footprint
6. **Memory monitoring**: Tracks memory usage throughout the pipeline

### Memory-Efficient Usage Examples

**For large datasets, use batch processing:**
```python
# Memory-efficient: Process in batches
for batch in preprocess_dataset(df_clean, batch_size=32):
    X_batch = batch['images']
    y_batch = batch['labels']
    # Train your model on this batch
    # Memory is automatically freed after each batch
```

**For small samples:**
```python
# Load all at once (only for small datasets)
data = preprocess_dataset(df_clean, sample_size=100)
```

## Functions Overview

### Cleaning Functions
- `check_image_validity()` - Validates image files
- `get_image_hash()` - Calculates MD5 hash for duplicate detection
- `clean_dataset()` - Main cleaning function

### Preprocessing Functions
- `load_image()` - Loads and resizes images
- `normalize_image()` - Normalizes image arrays
- `augment_image()` - Applies data augmentation
- `preprocess_dataset()` - Batch preprocessing

### Splitting Functions
- `split_dataset()` - Splits using existing test set
- `create_new_splits()` - Creates new train/val/test splits

### Visualization Functions
- `plot_class_distribution()` - Class distribution charts
- `plot_image_statistics()` - Image dimension and size statistics
- `plot_sample_images()` - Displays sample images
- `plot_class_comparison()` - Side-by-side class comparison
- `generate_summary_report()` - Comprehensive dataset summary

## Output

The script generates:
- Console output with dataset statistics
- Visualization plots (saved in `visualizations/` directory if using script)
- DataFrame with image metadata

## Notes

- The preprocessing functions support sampling for faster processing during exploration
- All functions include error handling for corrupted images
- The pipeline maintains class balance through stratified splitting
- Image normalization is optional and configurable

## License

This code is provided for educational and research purposes.

