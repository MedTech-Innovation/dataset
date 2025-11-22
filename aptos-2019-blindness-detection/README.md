# APTOS 2019 Blindness Detection - Data Preprocessing

This folder contains memory-efficient data preprocessing, cleaning, splitting, interpretation, and visualization code for the APTOS 2019 Blindness Detection (Diabetic Retinopathy) dataset.

## Contents

- `data_preprocessing.ipynb` - Main Jupyter notebook with complete preprocessing pipeline
- `train_split.csv` - Training split metadata (80% of data)
- `val_split.csv` - Validation split metadata (20% of data)
- `test_clean.csv` - Cleaned test dataset metadata

## Features

### 1. **Memory-Efficient Preprocessing**
- Batch processing using generators
- On-the-fly image preprocessing
- Early image resizing to reduce memory footprint
- Garbage collection after batch operations

### 2. **Data Cleaning**
- Missing/corrupted image file detection
- Image validation
- Dataset cleaning

### 3. **Data Splitting**
- Stratified train/validation split (80/20)
- Maintains class distribution
- Saves split metadata

### 4. **Data Interpretation**
- Dataset statistics and summaries
- Class distribution analysis
- Image dimension statistics
- Memory usage tracking

### 5. **Visualization**
- Diagnosis class distribution charts
- Sample images from each class
- Image statistics histograms
- Train/validation split comparison
- Original vs preprocessed image comparison

## Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn pillow
```

Optional (for advanced CLAHE preprocessing):
```bash
pip install opencv-python
```

## Usage

1. Place your dataset files in the parent directory:
   - `train.csv` - Training labels
   - `test.csv` - Test image IDs
   - `train_images/` - Training images folder
   - `test_images/` - Test images folder

2. Open and run `data_preprocessing.ipynb` in Jupyter Notebook

3. The notebook will:
   - Load and explore the data
   - Clean the dataset
   - Preprocess images (memory-efficient)
   - Split into train/validation sets
   - Generate visualizations
   - Save processed metadata

## Memory Optimization

The code is designed to minimize memory usage:
- Processes images in batches (configurable batch size)
- Uses generators instead of loading all images
- Efficient data types (uint8, float32)
- Explicit garbage collection
- Samples for statistics instead of full dataset

## Dataset Information

- **Training samples**: ~3,662 images
- **Test samples**: ~1,928 images
- **Classes**: 5 (0: No DR, 1: Mild, 2: Moderate, 3: Severe, 4: Proliferative DR)
- **Class imbalance**: Present (consider using class weights or resampling)

## Notes

- Images are processed on-the-fly during training to save memory
- Use the `batch_preprocess_images()` generator function for memory-efficient loading
- Adjust batch sizes and image dimensions based on your system's memory capacity

## Author

MedTech Innovation Team

## License

See repository license

