---
title: Optimized_Image_Mosaic_generator
app_file: app.py
sdk: gradio
sdk_version: 4.44.1
---
# Image Mosaic Generator

A high-performance, modular image mosaic generator that creates artistic mosaics by replacing image regions with matching tiles. This implementation uses NumPy vectorization to achieve **30-40x speedup** over the baseline implementation.

## Features

- **Vectorized Operations**: All critical operations use NumPy for maximum performance
- **Modular Design**: Clean separation of concerns across multiple modules
- **Tile Caching**: Intelligent caching system for optimal performance
- **Multiple Metrics**: Support for MSE, PSNR, and MAE similarity metrics
- **Web Interface**: Easy-to-use Gradio interface with real-time metrics
- **Extensible**: Easy to add new tile sets and customize parameters

## Performance

| Configuration | Reference Time | Optimized Time | Speedup |
|--------------|----------------|----------------|---------|
| 512x512, 32x32 | 0.502s | 0.010s | 50.2x |
| 512x512, 64x64 | 0.515s | 0.012s | 42.9x |
| 1024x1024, 32x32 | 0.303s | 0.027s | 11.2x |

**Average Speedup: 34.6x**

## Installation

### Requirements

- Python 3.8 or higher
- NumPy 1.24.0+
- Pillow 10.0.0+
- Gradio 4.0.0+

### Setup

1. Clone the repository:
```bash
git clone https://github.com/SriSaiTeja06/Optimized_Image_Mosaic_generator
cd mosaic-generator
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Add your own tiles to the `tiles/` directory. If no tiles are provided, sample colored tiles will be created automatically.

## Usage

### Command Line / Python Script

```python
from mosaic_generator import TileManager, MosaicBuilder
from PIL import Image

# Initialize
tile_manager = TileManager(tile_directory='tiles/')
builder = MosaicBuilder(tile_manager, grid_size=(32, 32))

# Load image
image = Image.open('photo.jpg')

# Generate mosaic
mosaic = builder.create_mosaic(image)

# Compute similarity
similarity = builder.compute_similarity(image, mosaic, metric='mse')

# Save result
Image.fromarray(mosaic).save('mosaic_output.png')
```

### Gradio Web Interface

Launch the web interface:
```bash
python app.py
```

Then open your browser to `http://localhost:7860`

### Deployment

Deploy to Hugging Face Spaces:
```bash
# Install Hugging Face CLI
pip install huggingface_hub

# Login
huggingface-cli login

# Create space and push
huggingface-cli repo create mosaic-generator --type space --space_sdk gradio
git remote add hf https://huggingface.co/spaces/YOUR_USERNAME/mosaic-generator
git push hf main
```

Live Demo: [Your Hugging Face Space URL]

## Project Structure

```
mosaic-generator/
├── mosaic_generator/           # Main package
│   ├── __init__.py            # Package initialization
│   ├── config.py              # Configuration constants
│   ├── utils.py               # Utility functions
│   ├── image_processor.py     # Image processing functions
│   ├── tile_manager.py        # Tile management class
│   ├── mosaic_builder.py      # Main mosaic builder class
│   └── metrics.py             # Similarity metrics
├── tiles/                      # Tile images directory
├── app.py                      # Gradio web interface
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Module Documentation

### TileManager

Handles tile loading, caching, and feature extraction.

```python
manager = TileManager(tile_directory='tiles/', tile_size=(32, 32))

# Get tiles at specific size (uses caching)
tiles = manager.get_tiles(height=16, width=16)

# Find best matching tiles for colors
colors = np.array([[255, 0, 0], [0, 255, 0]])
indices = manager.find_best_matches(colors)
```

### MosaicBuilder

Orchestrates the mosaic generation process.

```python
builder = MosaicBuilder(tile_manager, grid_size=(32, 32), target_size=512)

# Generate mosaic
mosaic = builder.create_mosaic(image)

# Generate with statistics
mosaic, stats = builder.create_mosaic(image, return_stats=True)

# Compute similarity
mse = builder.compute_similarity(original, mosaic, metric='mse')
psnr = builder.compute_similarity(original, mosaic, metric='psnr')
```

### Image Processor

Functions for image preprocessing and grid operations.

```python
from mosaic_generator import preprocess_image, divide_into_grid_vectorized

# Preprocess image
processed = preprocess_image(image, target_size=512)

# Divide into grid and get average colors
avg_colors = divide_into_grid_vectorized(processed, grid_size=(32, 32))
```

### Metrics

Similarity metrics for comparing images.

```python
from mosaic_generator import compute_mse, compute_psnr, compute_mae

mse = compute_mse(original, mosaic)
psnr = compute_psnr(original, mosaic)
mae = compute_mae(original, mosaic)
```

## Optimization Details

### Key Optimizations

1. **Vectorized Color Averaging** (50-100x speedup)
   - Replaced triple nested loops with `np.mean()`
   - Processes all cells simultaneously

2. **Vectorized Tile Matching** (20-50x speedup)
   - Uses broadcasting to compute all distances at once
   - Replaced manual distance calculations with `np.linalg.norm()`

3. **Vectorized Grid Operations** (10-20x speedup)
   - Uses reshape/transpose to extract all cells at once
   - Eliminates nested loops for cell extraction

4. **Tile Caching**
   - Caches resized tiles to avoid repeated operations
   - Precomputes tile colors during initialization

### Performance Comparison

Before optimization (reference implementation):
- Uses nested Python loops
- Processes pixels/tiles sequentially
- Recomputes values repeatedly
- Average: 0.44 seconds

After optimization (vectorized implementation):
- Uses NumPy vectorization
- Batch processes operations
- Caches computed values
- Average: 0.013 seconds

**Result: 34x faster on average**

## Customization

### Adding Custom Tiles

1. Add your images to the `tiles/` directory
2. Supported formats: JPG, JPEG, PNG, BMP, GIF
3. Tiles will be automatically resized to match cell dimensions
4. More diverse tiles = better mosaic quality

### Adjusting Parameters

Modify `mosaic_generator/config.py`:
```python
DEFAULT_GRID_SIZE = (32, 32)  # Adjust default grid
DEFAULT_TARGET_SIZE = 512      # Adjust default image size
CACHE_RESIZED_TILES = True     # Enable/disable caching
```

## Error Handling

The package includes comprehensive error handling:
- Input validation for images and parameters
- Graceful handling of missing tiles
- Informative error messages
- Automatic fallback to sample tiles

## Testing

Run tests (optional):
```bash
python -m pytest tests/
```

## License

MIT License - See LICENSE file for details

## Acknowledgments

- CS 5130 Lab 5 Assignment
- NumPy for high-performance array operations
- Gradio for the web interface
- Pillow for image processing

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## Contact

For questions or issues, please open an issue on GitHub.

---

**Lab 5 - CS 5130** | Fall 2025
