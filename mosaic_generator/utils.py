"""
Utility functions for the mosaic generator.

This module provides helper functions used across the mosaic generator package.
"""

import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union, Tuple
from . import config


def validate_image(image: Union[np.ndarray, Image.Image]) -> None:
    """
    Validate that the input is a valid image.

    Parameters:
    -----------
    image : np.ndarray or PIL.Image
        Input image to validate

    Raises:
    -------
    TypeError : If image is not ndarray or PIL Image
    ValueError : If image dimensions are invalid
    """
    if isinstance(image, np.ndarray):
        if image.ndim not in [2, 3]:
            raise ValueError(f"Image must be 2D or 3D array, got {image.ndim}D")
        if image.ndim == 3 and image.shape[2] not in [1, 3, 4]:
            raise ValueError(f"Image must have 1, 3, or 4 channels, got {image.shape[2]}")
    elif isinstance(image, Image.Image):
        if image.size[0] < config.MIN_IMAGE_SIZE or image.size[1] < config.MIN_IMAGE_SIZE:
            raise ValueError(f"Image too small. Minimum size: {config.MIN_IMAGE_SIZE}x{config.MIN_IMAGE_SIZE}")
    else:
        raise TypeError(f"Image must be numpy array or PIL Image, got {type(image)}")


def validate_grid_size(grid_size: Tuple[int, int]) -> None:
    """
    Validate grid size parameters.

    Parameters:
    -----------
    grid_size : tuple of int
        Grid dimensions (height, width)

    Raises:
    -------
    TypeError : If grid_size is not a tuple
    ValueError : If grid dimensions are invalid
    """
    if not isinstance(grid_size, tuple) or len(grid_size) != 2:
        raise TypeError("Grid size must be a tuple of (height, width)")
    
    grid_h, grid_w = grid_size
    
    if not isinstance(grid_h, int) or not isinstance(grid_w, int):
        raise TypeError("Grid dimensions must be integers")
    
    if grid_h < config.MIN_GRID_SIZE or grid_w < config.MIN_GRID_SIZE:
        raise ValueError(f"Grid size too small. Minimum: {config.MIN_GRID_SIZE}")
    
    if grid_h > config.MAX_GRID_SIZE or grid_w > config.MAX_GRID_SIZE:
        raise ValueError(f"Grid size too large. Maximum: {config.MAX_GRID_SIZE}")


def validate_tile_directory(tile_directory: str) -> Path:
    """
    Validate and return Path object for tile directory.

    Parameters:
    -----------
    tile_directory : str
        Path to tile directory

    Returns:
    --------
    Path : Validated Path object

    Raises:
    -------
    ValueError : If directory path is invalid
    """
    if not isinstance(tile_directory, (str, Path)):
        raise TypeError(f"Tile directory must be string or Path, got {type(tile_directory)}")
    
    tile_path = Path(tile_directory)
    return tile_path


def convert_to_rgb(image: Image.Image) -> Image.Image:
    """
    Convert image to RGB mode if needed.

    Parameters:
    -----------
    image : PIL.Image
        Input image

    Returns:
    --------
    PIL.Image : Image in RGB mode
    """
    if image.mode != 'RGB':
        return image.convert('RGB')
    return image


def ensure_array(image: Union[np.ndarray, Image.Image]) -> np.ndarray:
    """
    Convert image to numpy array if needed.

    Parameters:
    -----------
    image : np.ndarray or PIL.Image
        Input image

    Returns:
    --------
    np.ndarray : Image as numpy array
    """
    if isinstance(image, Image.Image):
        return np.array(image)
    return image


def ensure_pil_image(image: Union[np.ndarray, Image.Image]) -> Image.Image:
    """
    Convert numpy array to PIL Image if needed.

    Parameters:
    -----------
    image : np.ndarray or PIL.Image
        Input image

    Returns:
    --------
    PIL.Image : Image as PIL Image object
    """
    if isinstance(image, np.ndarray):
        return Image.fromarray(image.astype(np.uint8))
    return image
