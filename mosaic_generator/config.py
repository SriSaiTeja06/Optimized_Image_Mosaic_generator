"""
Configuration constants for the mosaic generator.

This module contains all configuration parameters and constants
used throughout the mosaic generation process.
"""

# Default parameters
DEFAULT_GRID_SIZE = (32, 32)
DEFAULT_TARGET_SIZE = 512
DEFAULT_TILE_SIZE = (32, 32)

# Valid image extensions
VALID_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}

# Grid size constraints
MIN_GRID_SIZE = 4
MAX_GRID_SIZE = 128

# Image size constraints
MIN_IMAGE_SIZE = 64
MAX_IMAGE_SIZE = 2048

# Performance settings
ENABLE_CACHING = True
CACHE_RESIZED_TILES = True

# Sample tile colors (used when no tiles are provided)
SAMPLE_TILE_COLORS = [
    (255, 0, 0),      # Red
    (0, 255, 0),      # Green
    (0, 0, 255),      # Blue
    (255, 255, 0),    # Yellow
    (255, 0, 255),    # Magenta
    (0, 255, 255),    # Cyan
    (255, 255, 255),  # White
    (128, 128, 128),  # Gray
    (0, 0, 0),        # Black
    (255, 128, 0),    # Orange
    (128, 0, 255),    # Purple
    (0, 128, 128),    # Teal
]
