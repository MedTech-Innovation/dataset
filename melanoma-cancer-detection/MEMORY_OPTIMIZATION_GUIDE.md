# Memory Optimization Guide

This guide explains how to use the memory-optimized features of the melanoma data pipeline to minimize RAM usage.

## Key Memory Optimizations Implemented

### 1. **Immediate Image Cleanup**
- Images are closed immediately after reading metadata
- No images kept in memory longer than necessary
- Automatic garbage collection every 1000 images

### 2. **Efficient Data Types**
- Uses `uint8` for images (1 byte per pixel) instead of `float32` (4 bytes)
- Only converts to `float32` when normalization is needed
- Optimizes DataFrame column types (int8, int16, int32 based on value ranges)

### 3. **Batch Processing with Generators**
- Process images in batches instead of loading all at once
- Memory is freed after each batch
- Perfect for large datasets

### 4. **In-Place Operations**
- Normalization can be done in-place to avoid copying arrays
- Reduces memory footprint during preprocessing

## Usage Examples

### Example 1: Memory-Efficient Batch Processing (RECOMMENDED)

**For large datasets, use the generator:**

```python
# Process in batches - only loads 32 images at a time
for batch in preprocess_dataset(df_clean, batch_size=32):
    X_batch = batch['images']  # Shape: (32, 224, 224, 3)
    y_batch = batch['labels']   # Shape: (32,)
    
    # Train your model on this batch
    model.fit(X_batch, y_batch, epochs=1, verbose=0)
    
    # Memory is automatically freed after each iteration
```

**Memory usage:** ~50-100 MB per batch (instead of 10+ GB for full dataset)

### Example 2: Small Sample Processing

**For testing or small datasets:**

```python
# Load a small sample (e.g., 100 images)
data = preprocess_dataset(df_clean, sample_size=100)
X = data['images']
y = data['labels']
```

**Memory usage:** ~50-200 MB depending on image size

### Example 3: Custom Batch Size

**Adjust batch size based on available RAM:**

```python
# For systems with 4GB RAM
for batch in preprocess_dataset(df_clean, batch_size=16):
    process_batch(batch)

# For systems with 8GB+ RAM
for batch in preprocess_dataset(df_clean, batch_size=64):
    process_batch(batch)
```

## Memory Usage Estimates

| Operation | Batch Size | Approximate RAM Usage |
|-----------|------------|----------------------|
| Data Cleaning | N/A | 100-500 MB |
| Batch Preprocessing | 16 | 30-50 MB |
| Batch Preprocessing | 32 | 50-100 MB |
| Batch Preprocessing | 64 | 100-200 MB |
| Full Dataset (10,000 images) | None | 5-10 GB |

## Tips for Maximum Memory Efficiency

1. **Always use batch processing for large datasets**
   ```python
   # ✅ Good - uses generator
   for batch in preprocess_dataset(df, batch_size=32):
       process(batch)
   
   # ❌ Bad - loads everything
   data = preprocess_dataset(df)  # Uses 5-10 GB RAM
   ```

2. **Clear variables when done**
   ```python
   # After processing
   del data
   clear_memory()  # Force garbage collection
   ```

3. **Use appropriate batch sizes**
   - 4GB RAM: batch_size=16
   - 8GB RAM: batch_size=32-64
   - 16GB+ RAM: batch_size=64-128

4. **Monitor memory usage**
   ```python
   print(f"Memory: {get_memory_usage():.1f} MB")
   ```

5. **Process splits separately**
   ```python
   # Process train, val, test separately
   train_data = preprocess_dataset(splits['train'], batch_size=32)
   val_data = preprocess_dataset(splits['val'], batch_size=32)
   test_data = preprocess_dataset(splits['test'], batch_size=32)
   ```

## Memory-Saving Features

### Automatic Optimizations
- ✅ Images closed immediately after use
- ✅ Periodic garbage collection (every 1000 images)
- ✅ DataFrame dtype optimization
- ✅ Efficient numpy array types
- ✅ In-place operations where possible

### Manual Optimizations You Can Do
- Use `sample_size` parameter for testing
- Process one split at a time
- Clear variables with `del` and `clear_memory()`
- Use smaller batch sizes if memory is limited

## Troubleshooting

### "Out of Memory" Error

1. **Reduce batch size:**
   ```python
   # Try smaller batches
   for batch in preprocess_dataset(df, batch_size=8):
       process(batch)
   ```

2. **Process in smaller chunks:**
   ```python
   # Process first 1000 images
   df_sample = df.head(1000)
   for batch in preprocess_dataset(df_sample, batch_size=16):
       process(batch)
   ```

3. **Clear memory between operations:**
   ```python
   clear_memory()
   ```

### High Memory Usage During Visualization

- Visualizations are saved to disk to free memory
- Close figures explicitly: `plt.close(fig)`
- Process visualizations one at a time

## Performance vs Memory Trade-offs

| Approach | Memory Usage | Speed | Use Case |
|----------|--------------|-------|----------|
| Batch Processing (32) | Low (~100 MB) | Medium | Large datasets, limited RAM |
| Batch Processing (64) | Medium (~200 MB) | Fast | Medium datasets, 8GB+ RAM |
| Full Load | High (5-10 GB) | Fastest | Small datasets, 16GB+ RAM |

**Recommendation:** Always start with batch processing (batch_size=32) and adjust based on your system.

