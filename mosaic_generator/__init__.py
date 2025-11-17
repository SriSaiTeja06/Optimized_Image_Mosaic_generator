"""
Mosaic Generator Package

A modular, optimized package for creating image mosaics using vectorized operations.

Main Components:
- TileManager: Handles tile loading, caching, and matching
- MosaicBuilder: Orchestrates mosaic generation
- Image processing functions: Grid division and reconstruction
- Metrics: Similarity measurements between images

Example:
--------
>>> from mosaic_generator import TileManager, MosaicBuilder
>>> from PIL import Image
>>>
>>> # Initialize
>>> tile_manager = TileManager('tiles/')
>>> builder = MosaicBuilder(tile_manager, grid_size=(32, 32))
>>>
>>> # Generate mosaic
>>> image = Image.open('photo.jpg')
>>> mosaic = builder.create_mosaic(image)
>>> similarity = builder.compute_similarity(image, mosaic)
"""

__version__ = '1.0.0'
__author__ = 'CS 5130 Lab 5'

from .tile_manager import TileManager
from .mosaic_builder import MosaicBuilder
from .image_processor import preprocess_image, divide_into_grid_vectorized, reconstruct_from_tiles
from .metrics import compute_mse, compute_psnr, compute_mae, compute_similarity_score
from . import config

__all__ = [
    'TileManager',
    'MosaicBuilder',
    'preprocess_image',
    'divide_into_grid_vectorized',
    'reconstruct_from_tiles',
    'compute_mse',
    'compute_psnr',
    'compute_mae',
    'compute_similarity_score',
    'config',
]
