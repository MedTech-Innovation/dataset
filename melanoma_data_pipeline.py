"""
Melanoma Cancer Dataset - Data Pipeline Script

This script provides functions for:
1. Data Cleaning
2. Data Preprocessing
3. Data Splitting
4. Data Visualization & Interpretation

Usage:
    python melanoma_data_pipeline.py
"""

import os
import gc
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from pathlib import Path
import hashlib
from collections import Counter
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Memory optimization settings
np.seterr(divide='ignore', invalid='ignore')  # Suppress numpy warnings

# ============================================================================
# MEMORY MANAGEMENT UTILITIES
# ============================================================================

def get_memory_usage():
    """Get current memory usage in MB."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024  # Convert to MB
    except ImportError:
        return None

def clear_memory():
    """Force garbage collection to free memory."""
    gc.collect()
    if hasattr(gc, 'set_threshold'):
        gc.set_threshold(700, 10, 10)  # Optimize GC thresholds

def optimize_dataframe_memory(df):
    """Optimize DataFrame memory usage by using appropriate dtypes."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            elif str(col_type)[:5] == 'float':
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float32)  # Use float32 instead of float16 for stability
    return df


# ============================================================================
# DATA CLEANING FUNCTIONS
# ============================================================================

def check_image_validity(image_path):
    """Check if an image file is valid and can be opened. Memory-efficient version."""
    try:
        img = Image.open(image_path)
        img.verify()  # Verify it's a valid image
        img.close()  # Explicitly close to free memory
        del img
        return True, None
    except Exception as e:
        return False, str(e)


def get_image_hash(image_path):
    """Calculate MD5 hash of an image file."""
    hash_md5 = hashlib.md5()
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def clean_dataset(base_dir='.'):
    """
    Clean the dataset by:
    1. Checking for corrupted images
    2. Finding duplicate images
    3. Collecting image statistics
    
    Returns:
        df: DataFrame with image information
        corrupted_files: List of corrupted file information
        duplicates: List of duplicate file information
    """
    base_path = Path(base_dir)
    data_info = []
    corrupted_files = []
    image_hashes = {}
    duplicates = []
    
    # Process train and test directories
    for split in ['train', 'test']:
        split_path = base_path / split
        if not split_path.exists():
            continue
            
        for class_name in ['benign', 'malignant']:
            class_path = split_path / class_name
            if not class_path.exists():
                continue
            
            print(f"Processing {split}/{class_name}...")
            
            for img_file in class_path.glob('*.jpg'):
                # Check validity
                is_valid, error = check_image_validity(img_file)
                
                if not is_valid:
                    corrupted_files.append({
                        'file': str(img_file),
                        'error': error
                    })
                    continue
                
                # Get image info
                try:
                    img = Image.open(img_file)
                    width, height = img.size
                    mode = img.mode
                    img.close()  # Close immediately after getting info
                    del img
                    
                    img_hash = get_image_hash(img_file)
                    
                    # Check for duplicates
                    if img_hash in image_hashes:
                        duplicates.append({
                            'file': str(img_file),
                            'duplicate_of': image_hashes[img_hash]
                        })
                    else:
                        image_hashes[img_hash] = str(img_file)
                    
                    data_info.append({
                        'file_path': str(img_file),
                        'split': split,
                        'class': class_name,
                        'width': width,
                        'height': height,
                        'mode': mode,
                        'file_size': img_file.stat().st_size,
                        'hash': img_hash
                    })
                    
                    # Periodic garbage collection for large datasets
                    if len(data_info) % 1000 == 0:
                        gc.collect()
                        
                except Exception as e:
                    corrupted_files.append({
                        'file': str(img_file),
                        'error': str(e)
                    })
    
    # Create DataFrame and optimize memory
    df = pd.DataFrame(data_info)
    df = optimize_dataframe_memory(df)
    
    # Clear large lists from memory
    del data_info
    clear_memory()
    
    print(f"\nDataset Summary:")
    print(f"Total valid images: {len(df)}")
    print(f"Corrupted images: {len(corrupted_files)}")
    print(f"Duplicate images: {len(duplicates)}")
    
    if get_memory_usage():
        print(f"Memory usage: {get_memory_usage():.1f} MB")
    
    if corrupted_files:
        print("\nCorrupted files:")
        for item in corrupted_files[:10]:  # Show first 10
            print(f"  {item['file']}: {item['error']}")
    
    if duplicates:
        print("\nDuplicate files (first 10):")
        for item in duplicates[:10]:
            print(f"  {item['file']} -> {item['duplicate_of']}")
    
    return df, corrupted_files, duplicates


# ============================================================================
# DATA PREPROCESSING FUNCTIONS
# ============================================================================

def load_image(image_path, target_size=(224, 224), grayscale=False, dtype=np.uint8):
    """
    Load and preprocess an image. Memory-efficient version.
    
    Parameters:
    - image_path: Path to the image file
    - target_size: Tuple of (width, height) for resizing
    - grayscale: If True, convert to grayscale
    - dtype: Data type for array (uint8 saves memory vs float32)
    
    Returns:
    - Preprocessed image as numpy array
    """
    try:
        img = Image.open(image_path)
        
        # Convert to RGB if needed
        if img.mode != 'RGB' and not grayscale:
            img = img.convert('RGB')
        elif grayscale:
            img = img.convert('L')
        
        # Resize image
        img = img.resize(target_size, Image.Resampling.LANCZOS)
        
        # Convert to numpy array with specified dtype
        img_array = np.array(img, dtype=dtype)
        
        # Close image immediately
        img.close()
        del img
        
        return img_array
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None


def normalize_image(img_array, method='standard', inplace=False):
    """
    Normalize image array. Memory-efficient version.
    
    Parameters:
    - img_array: Image as numpy array
    - method: 'standard' (0-1), 'z-score' (mean=0, std=1), or 'minmax'
    - inplace: If True, modify array in place (saves memory)
    
    Returns:
    - Normalized image array
    """
    if not inplace:
        img_array = img_array.copy()
    
    # Use float32 for normalization (required for ML models)
    if img_array.dtype != np.float32:
        img_array = img_array.astype(np.float32)
    
    if method == 'standard':
        # Normalize to [0, 1] - inplace operation
        img_array /= 255.0
    elif method == 'z-score':
        # Z-score normalization
        mean = np.mean(img_array)
        std = np.std(img_array)
        if std > 0:
            img_array -= mean
            img_array /= std
    elif method == 'minmax':
        # Min-max normalization
        min_val = np.min(img_array)
        max_val = np.max(img_array)
        if max_val > min_val:
            img_array -= min_val
            img_array /= (max_val - min_val)
    
    return img_array


def augment_image(img_array, augmentation_type='horizontal_flip'):
    """
    Apply data augmentation to an image.
    
    Parameters:
    - img_array: Image as numpy array
    - augmentation_type: Type of augmentation
      Options: 'horizontal_flip', 'vertical_flip', 'rotate', 'brightness', 'contrast'
    
    Returns:
    - Augmented image array
    """
    if augmentation_type == 'horizontal_flip':
        return np.fliplr(img_array)
    elif augmentation_type == 'vertical_flip':
        return np.flipud(img_array)
    elif augmentation_type == 'rotate':
        angle = np.random.choice([90, 180, 270])
        return np.rot90(img_array, k=angle//90)
    elif augmentation_type == 'brightness':
        factor = np.random.uniform(0.7, 1.3)
        return np.clip(img_array * factor, 0, 255).astype(np.uint8)
    elif augmentation_type == 'contrast':
        factor = np.random.uniform(0.7, 1.3)
        mean = np.mean(img_array)
        return np.clip((img_array - mean) * factor + mean, 0, 255).astype(np.uint8)
    else:
        return img_array


def preprocess_dataset_generator(df, target_size=(224, 224), normalize=True, batch_size=32):
    """
    Generator function for preprocessing dataset in batches. Memory-efficient.
    
    Parameters:
    - df: DataFrame with image information
    - target_size: Target image size
    - normalize: Whether to normalize images
    - batch_size: Number of images to process per batch
    
    Yields:
    - Dictionary with batch of preprocessed images, labels, and file paths
    """
    images_batch = []
    labels_batch = []
    file_paths_batch = []
    
    for idx, row in df.iterrows():
        img_array = load_image(row['file_path'], target_size=target_size, dtype=np.uint8)
        
        if img_array is not None:
            if normalize:
                img_array = normalize_image(img_array, method='standard', inplace=False)
            
            images_batch.append(img_array)
            labels_batch.append(1 if row['class'] == 'malignant' else 0)
            file_paths_batch.append(row['file_path'])
            
            # Yield batch when full
            if len(images_batch) >= batch_size:
                yield {
                    'images': np.array(images_batch, dtype=np.float32 if normalize else np.uint8),
                    'labels': np.array(labels_batch, dtype=np.uint8),
                    'file_paths': file_paths_batch.copy()
                }
                # Clear batch
                images_batch.clear()
                labels_batch.clear()
                file_paths_batch.clear()
                gc.collect()  # Force garbage collection
    
    # Yield remaining items
    if images_batch:
        yield {
            'images': np.array(images_batch, dtype=np.float32 if normalize else np.uint8),
            'labels': np.array(labels_batch, dtype=np.uint8),
            'file_paths': file_paths_batch
        }
        images_batch.clear()
        labels_batch.clear()
        file_paths_batch.clear()
        gc.collect()


def preprocess_dataset(df, target_size=(224, 224), normalize=True, sample_size=None, batch_size=32):
    """
    Preprocess the entire dataset. Memory-optimized version with batch processing.
    
    Parameters:
    - df: DataFrame with image information
    - target_size: Target image size
    - normalize: Whether to normalize images
    - sample_size: If specified, only process this many images per class
    - batch_size: Process in batches to save memory (None = load all)
    
    Returns:
    - Dictionary with preprocessed images and labels (or generator if batch_size is set)
    """
    # Sample if needed
    if sample_size:
        df_sampled = df.groupby(['split', 'class']).apply(
            lambda x: x.sample(min(len(x), sample_size))
        ).reset_index(drop=True)
    else:
        df_sampled = df
    
    print(f"Preprocessing {len(df_sampled)} images...")
    
    # If batch_size is None, process all at once (uses more memory)
    if batch_size is None:
        images = []
        labels = []
        file_paths = []
        
        for idx, row in df_sampled.iterrows():
            img_array = load_image(row['file_path'], target_size=target_size, dtype=np.uint8)
            
            if img_array is not None:
                if normalize:
                    img_array = normalize_image(img_array, method='standard', inplace=False)
                
                images.append(img_array)
                labels.append(1 if row['class'] == 'malignant' else 0)
                file_paths.append(row['file_path'])
            
            if (idx + 1) % 100 == 0:
                print(f"Processed {idx + 1}/{len(df_sampled)} images")
                gc.collect()  # Periodic cleanup
        
        return {
            'images': np.array(images, dtype=np.float32 if normalize else np.uint8),
            'labels': np.array(labels, dtype=np.uint8),
            'file_paths': file_paths
        }
    else:
        # Return generator for batch processing
        return preprocess_dataset_generator(df_sampled, target_size, normalize, batch_size)


# ============================================================================
# DATA SPLITTING FUNCTIONS
# ============================================================================

def split_dataset(df, test_size=0.2, val_size=0.1, random_state=42):
    """
    Split dataset into train, validation, and test sets.
    
    Note: Since we already have a test set, this function will:
    1. Use existing test set
    2. Split train set into train and validation
    
    Parameters:
    - df: DataFrame with image information
    - test_size: Proportion of data for test set (if recreating splits)
    - val_size: Proportion of train data for validation set
    - random_state: Random seed for reproducibility
    
    Returns:
    - Dictionary with train, val, test DataFrames
    """
    # Separate existing train and test sets
    train_df = df[df['split'] == 'train'].copy()
    test_df = df[df['split'] == 'test'].copy()
    
    # Split train into train and validation
    train_df_split, val_df = train_test_split(
        train_df,
        test_size=val_size,
        random_state=random_state,
        stratify=train_df['class']  # Maintain class distribution
    )
    
    print("Dataset Split Summary:")
    print(f"\nTrain set: {len(train_df_split)} images")
    print(train_df_split['class'].value_counts())
    
    print(f"\nValidation set: {len(val_df)} images")
    print(val_df['class'].value_counts())
    
    print(f"\nTest set: {len(test_df)} images")
    print(test_df['class'].value_counts())
    
    return {
        'train': train_df_split,
        'val': val_df,
        'test': test_df
    }


def create_new_splits(df, train_size=0.7, val_size=0.15, test_size=0.15, random_state=42):
    """
    Create new train/val/test splits from the entire dataset.
    """
    # First split: train + (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_size + test_size),
        random_state=random_state,
        stratify=df['class']
    )
    
    # Second split: val and test
    val_ratio = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_ratio),
        random_state=random_state,
        stratify=temp_df['class']
    )
    
    print("New Dataset Split Summary:")
    print(f"\nTrain set: {len(train_df)} images ({len(train_df)/len(df)*100:.1f}%)")
    print(train_df['class'].value_counts())
    
    print(f"\nValidation set: {len(val_df)} images ({len(val_df)/len(df)*100:.1f}%)")
    print(val_df['class'].value_counts())
    
    print(f"\nTest set: {len(test_df)} images ({len(test_df)/len(df)*100:.1f}%)")
    print(test_df['class'].value_counts())
    
    return {
        'train': train_df,
        'val': val_df,
        'test': test_df
    }


# ============================================================================
# DATA VISUALIZATION FUNCTIONS
# ============================================================================

def plot_class_distribution(df, title="Class Distribution", save_path=None):
    """Plot class distribution across splits."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Overall class distribution
    class_counts = df['class'].value_counts()
    axes[0].bar(class_counts.index, class_counts.values, color=['green', 'red'])
    axes[0].set_title('Overall Class Distribution')
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Count')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Class distribution by split
    split_class = pd.crosstab(df['split'], df['class'])
    split_class.plot(kind='bar', ax=axes[1], color=['green', 'red'])
    axes[1].set_title('Class Distribution by Split')
    axes[1].set_xlabel('Split')
    axes[1].set_ylabel('Count')
    axes[1].legend(title='Class')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    # Print statistics
    print("\nClass Distribution Statistics:")
    print(f"Benign: {class_counts.get('benign', 0)} ({class_counts.get('benign', 0)/len(df)*100:.1f}%)")
    print(f"Malignant: {class_counts.get('malignant', 0)} ({class_counts.get('malignant', 0)/len(df)*100:.1f}%)")


def plot_image_statistics(df, save_path=None):
    """Plot image size and file size statistics."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Image width distribution
    axes[0, 0].hist(df['width'], bins=50, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Image Width Distribution')
    axes[0, 0].set_xlabel('Width (pixels)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].grid(alpha=0.3)
    
    # Image height distribution
    axes[0, 1].hist(df['height'], bins=50, color='lightcoral', edgecolor='black')
    axes[0, 1].set_title('Image Height Distribution')
    axes[0, 1].set_xlabel('Height (pixels)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].grid(alpha=0.3)
    
    # File size distribution
    axes[1, 0].hist(df['file_size'] / 1024, bins=50, color='lightgreen', edgecolor='black')
    axes[1, 0].set_title('File Size Distribution')
    axes[1, 0].set_xlabel('File Size (KB)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(alpha=0.3)
    
    # Width vs Height scatter
    scatter = axes[1, 1].scatter(df['width'], df['height'], 
                                c=[1 if c == 'malignant' else 0 for c in df['class']],
                                cmap='RdYlGn', alpha=0.5, s=20)
    axes[1, 1].set_title('Image Dimensions (Width vs Height)')
    axes[1, 1].set_xlabel('Width (pixels)')
    axes[1, 1].set_ylabel('Height (pixels)')
    axes[1, 1].grid(alpha=0.3)
    plt.colorbar(scatter, ax=axes[1, 1], label='Class (0=Benign, 1=Malignant)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    # Print statistics
    print("\nImage Statistics:")
    print(f"Width - Mean: {df['width'].mean():.1f}, Std: {df['width'].std():.1f}, Min: {df['width'].min()}, Max: {df['width'].max()}")
    print(f"Height - Mean: {df['height'].mean():.1f}, Std: {df['height'].std():.1f}, Min: {df['height'].min()}, Max: {df['height'].max()}")
    print(f"File Size - Mean: {df['file_size'].mean()/1024:.1f} KB, Std: {df['file_size'].std()/1024:.1f} KB")


def plot_sample_images(df, n_samples=8, class_name=None, save_path=None):
    """Plot sample images from the dataset. Memory-efficient version."""
    if class_name:
        df_filtered = df[df['class'] == class_name].sample(n=n_samples)
        title = f'Sample {class_name.capitalize()} Images'
    else:
        df_filtered = df.sample(n=n_samples)
        title = 'Sample Images from Dataset'
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for idx, (_, row) in enumerate(df_filtered.iterrows()):
        try:
            img = Image.open(row['file_path'])
            axes[idx].imshow(img)
            axes[idx].set_title(f"{row['class']}\n{row['width']}x{row['height']}")
            axes[idx].axis('off')
            img.close()  # Close immediately
            del img
        except Exception as e:
            axes[idx].text(0.5, 0.5, f'Error: {str(e)}', 
                         ha='center', va='center', transform=axes[idx].transAxes)
            axes[idx].axis('off')
    
    plt.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)  # Close figure to free memory
    else:
        plt.show()
    
    # Clean up
    del df_filtered
    clear_memory()


def plot_class_comparison(df, n_samples=4, save_path=None):
    """Plot side-by-side comparison of benign and malignant images. Memory-efficient version."""
    benign_samples = df[df['class'] == 'benign'].sample(n=n_samples)
    malignant_samples = df[df['class'] == 'malignant'].sample(n=n_samples)
    
    fig, axes = plt.subplots(2, n_samples, figsize=(4*n_samples, 8))
    
    # Benign images
    for idx, (_, row) in enumerate(benign_samples.iterrows()):
        try:
            img = Image.open(row['file_path'])
            axes[0, idx].imshow(img)
            axes[0, idx].set_title(f'Benign\n{row["width"]}x{row["height"]}')
            axes[0, idx].axis('off')
            img.close()
            del img
        except Exception as e:
            axes[0, idx].text(0.5, 0.5, f'Error', ha='center', va='center')
            axes[0, idx].axis('off')
    
    # Malignant images
    for idx, (_, row) in enumerate(malignant_samples.iterrows()):
        try:
            img = Image.open(row['file_path'])
            axes[1, idx].imshow(img)
            axes[1, idx].set_title(f'Malignant\n{row["width"]}x{row["height"]}')
            axes[1, idx].axis('off')
            img.close()
            del img
        except Exception as e:
            axes[1, idx].text(0.5, 0.5, f'Error', ha='center', va='center')
            axes[1, idx].axis('off')
    
    plt.suptitle('Class Comparison: Benign vs Malignant', fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)  # Close figure to free memory
    else:
        plt.show()
    
    # Clean up
    del benign_samples, malignant_samples
    clear_memory()


def generate_summary_report(df, splits_dict=None):
    """Generate a comprehensive summary report of the dataset."""
    print("=" * 60)
    print("DATASET SUMMARY REPORT")
    print("=" * 60)
    
    print("\n1. DATASET OVERVIEW")
    print(f"   Total Images: {len(df)}")
    print(f"   Total Classes: {df['class'].nunique()}")
    print(f"   Classes: {', '.join(df['class'].unique())}")
    
    print("\n2. CLASS DISTRIBUTION")
    for class_name in df['class'].unique():
        count = len(df[df['class'] == class_name])
        percentage = count / len(df) * 100
        print(f"   {class_name.capitalize()}: {count} ({percentage:.1f}%)")
    
    print("\n3. SPLIT DISTRIBUTION")
    for split_name in df['split'].unique():
        count = len(df[df['split'] == split_name])
        percentage = count / len(df) * 100
        print(f"   {split_name.capitalize()}: {count} ({percentage:.1f}%)")
    
    print("\n4. IMAGE DIMENSIONS")
    print(f"   Width - Mean: {df['width'].mean():.1f}px, Range: {df['width'].min()}-{df['width'].max()}px")
    print(f"   Height - Mean: {df['height'].mean():.1f}px, Range: {df['height'].min()}-{df['height'].max()}px")
    print(f"   Aspect Ratio - Mean: {(df['width']/df['height']).mean():.2f}")
    
    print("\n5. FILE SIZES")
    print(f"   Mean: {df['file_size'].mean()/1024:.1f} KB")
    print(f"   Median: {df['file_size'].median()/1024:.1f} KB")
    print(f"   Range: {df['file_size'].min()/1024:.1f} - {df['file_size'].max()/1024:.1f} KB")
    
    print("\n6. IMAGE MODES")
    mode_counts = df['mode'].value_counts()
    for mode, count in mode_counts.items():
        print(f"   {mode}: {count}")
    
    if splits_dict:
        print("\n7. TRAIN/VAL/TEST SPLITS")
        for split_name, split_df in splits_dict.items():
            print(f"\n   {split_name.upper()}:")
            print(f"      Total: {len(split_df)} images")
            for class_name in split_df['class'].unique():
                count = len(split_df[split_df['class'] == class_name])
                print(f"      {class_name.capitalize()}: {count}")
    
    print("\n" + "=" * 60)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("Starting Melanoma Dataset Pipeline (Memory-Optimized)...")
    print("=" * 60)
    
    initial_memory = get_memory_usage()
    if initial_memory:
        print(f"Initial memory usage: {initial_memory:.1f} MB")
    
    # Step 1: Data Cleaning
    print("\n[STEP 1] Data Cleaning...")
    df_clean, corrupted, duplicates = clean_dataset()
    
    if get_memory_usage():
        print(f"Memory after cleaning: {get_memory_usage():.1f} MB")
    
    # Step 2: Data Splitting
    print("\n[STEP 2] Data Splitting...")
    splits = split_dataset(df_clean, val_size=0.15)
    clear_memory()  # Clean up after splitting
    
    # Step 3: Generate Summary Report
    print("\n[STEP 3] Generating Summary Report...")
    generate_summary_report(df_clean, splits)
    
    # Step 4: Visualizations (one at a time to save memory)
    print("\n[STEP 4] Generating Visualizations...")
    
    # Create output directory for plots
    os.makedirs('visualizations', exist_ok=True)
    
    print("  - Class distribution...")
    plot_class_distribution(df_clean, save_path='visualizations/class_distribution.png')
    clear_memory()
    
    print("  - Image statistics...")
    plot_image_statistics(df_clean, save_path='visualizations/image_statistics.png')
    clear_memory()
    
    print("  - Sample images...")
    plot_sample_images(df_clean, n_samples=8, save_path='visualizations/sample_images.png')
    clear_memory()
    
    print("  - Class comparison...")
    plot_class_comparison(df_clean, n_samples=4, save_path='visualizations/class_comparison.png')
    clear_memory()
    
    final_memory = get_memory_usage()
    if final_memory:
        print(f"\nFinal memory usage: {final_memory:.1f} MB")
        if initial_memory:
            print(f"Memory increase: {final_memory - initial_memory:.1f} MB")
    
    print("\nPipeline completed successfully!")
    print("Visualizations saved in 'visualizations' directory.")
    print("\nTIP: Use preprocess_dataset() with batch_size parameter for memory-efficient preprocessing!")

