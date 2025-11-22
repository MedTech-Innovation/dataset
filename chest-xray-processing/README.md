# Chest X-Ray Dataset Processing Pipeline

Memory-efficient preprocessing, splitting, and visualization tools for the chest X-ray pneumonia detection dataset.

## Features

- **Memory-Efficient Preprocessing**: Uses generators and batch processing to minimize memory usage
- **Data Splitting**: Analyze existing splits or create custom stratified splits
- **Visualization**: Generate comprehensive visualizations and statistics without loading entire dataset
- **Jupyter Notebook**: All functionality in an interactive notebook format

## Installation

Install required packages:

```bash
pip install -r requirements.txt
```

For Jupyter Notebook support:

```bash
pip install jupyter notebook
```

## Dataset Structure

Expected directory structure:
```
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── test/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── val/
    ├── NORMAL/
    └── PNEUMONIA/
```

## Usage

### Quick Start

Open and run the Jupyter Notebook:

```bash
jupyter notebook chest_xray_processing.ipynb
```

Or use JupyterLab:

```bash
jupyter lab chest_xray_processing.ipynb
```

### Notebook Structure

The notebook is organized into sections:

1. **Installation and Setup** - Install dependencies and import libraries
2. **Memory-Efficient Image Preprocessing** - Clean and preprocess images using generators
3. **Run Preprocessing** - Execute preprocessing on all splits
4. **Data Splitting** - Analyze existing splits or create custom splits
5. **Data Visualization** - Generate comprehensive visualizations

### Notebook Sections

- **Cell 1**: Installation command (uncomment if needed)
- **Cell 2**: Import all required libraries and setup configuration
- **Cell 3**: Define preprocessing classes and initialize
- **Cell 4**: Run preprocessing on dataset
- **Cell 5**: Define splitting utilities
- **Cell 6**: Analyze existing splits
- **Cell 7**: Create custom split (optional)
- **Cell 8**: Define visualization classes
- **Cell 9**: Generate all visualizations

### Running the Notebook

1. Open `chest_xray_processing.ipynb` in Jupyter
2. Run all cells sequentially (or run individual cells as needed)
3. All outputs will be saved to the `outputs/` directory
4. Visualizations will be displayed inline and saved to `outputs/visualizations/`

## Memory Efficiency Features

1. **Generator-Based Loading**: Images are loaded in batches using generators, not all at once
2. **Lazy Evaluation**: Only processes what's needed when needed
3. **Garbage Collection**: Explicit garbage collection after batch processing
4. **Path-Based Splitting**: Splits use file paths instead of loaded images
5. **Sample-Based Statistics**: Statistics computed from samples, not entire dataset

## Output Structure

After running the notebook:

```
outputs/
├── preprocessed/          # Preprocessing statistics
├── split_info.json       # Split information
└── visualizations/
    ├── class_distribution.png
    ├── sample_images.png
    ├── image_statistics.png
    └── dataset_summary.txt
```

## Configuration

You can modify these variables in the notebook setup cell:

- `BASE_PATH`: Path to dataset directory (default: `"chest_xray"`)
- `OUTPUT_DIR`: Output directory (default: `"outputs"`)
- `TARGET_SIZE`: Target image size for preprocessing (default: `(224, 224)`)
- `BATCH_SIZE`: Batch size for processing (default: `32`)

## Memory Requirements

- **Minimal**: Uses generators and batch processing
- **Recommended RAM**: 4GB+ for comfortable operation
- **Batch Size**: Adjust `BATCH_SIZE` in the notebook based on available memory (lower = less memory)

## Notes

- All images are automatically validated before processing
- Invalid/corrupted images are skipped with warnings
- All operations maintain class distribution (stratified)
- Visualizations use sample-based approach for memory efficiency
- All plots are displayed inline in the notebook and saved to disk

## Example Output

The notebook will generate:
- Preprocessing statistics for each split
- Class distribution analysis with bar and pie charts
- Sample image visualizations (8 images per class)
- Image dimension and file size statistics
- Comprehensive dataset summary report

## Tips

- Run cells individually to see results step by step
- Modify configuration variables at the top to customize behavior
- Adjust `BATCH_SIZE` if you encounter memory issues
- Visualizations are interactive in Jupyter and saved as high-resolution PNG files

