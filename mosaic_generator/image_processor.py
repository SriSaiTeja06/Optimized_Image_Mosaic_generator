"""
Image processing functions for mosaic generation.

This module handles image loading, preprocessing, and grid division operations.
"""

import numpy as np
from PIL import Image
from typing import Union, Tuple
from . import config
from . import utils


def preprocess_image(
    image: Union[np.ndarray, Image.Image],
    target_size: int = config.DEFAULT_TARGET_SIZE
) -> np.ndarray:
    """
    Preprocess input image: resize and ensure RGB format.

    Parameters:
    -----------
    image : np.ndarray or PIL.Image
        Input image
    target_size : int, optional
        Target size for the image (will be square), default from config

    Returns:
    --------
    np.ndarray : Preprocessed image as numpy array (target_size, target_size, 3)

    Raises:
    -------
    ValueError : If target_size is invalid

    Example:
    --------
    >>> from PIL import Image
    >>> img = Image.open('photo.jpg')
    >>> processed = preprocess_image(img, target_size=512)
    >>> processed.shape
    (512, 512, 3)
    """
    if target_size < config.MIN_IMAGE_SIZE or target_size > config.MAX_IMAGE_SIZE:
        raise ValueError(
            f"Target size must be between {config.MIN_IMAGE_SIZE} and {config.MAX_IMAGE_SIZE}"
        )
    
    utils.validate_image(image)
    
    # Convert to PIL Image if needed
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    # Convert to RGB
    image = utils.convert_to_rgb(image)
    
    # Resize to square
    image = image.resize((target_size, target_size), Image.BILINEAR)
    
    return np.array(image, dtype=np.uint8)


def divide_into_grid_vectorized(
    image: np.ndarray,
    grid_size: Tuple[int, int]
) -> np.ndarray:
    """
    Divide image into grid cells using vectorized operations.

    This function uses NumPy reshape and transpose operations to efficiently
    extract all grid cells at once, computing average colors simultaneously.

    Parameters:
    -----------
    image : np.ndarray
        Input image array (height, width, 3)
    grid_size : tuple of int
        Grid dimensions (grid_height, grid_width)

    Returns:
    --------
    np.ndarray : Average colors for all cells, shape (n_cells, 3)

    Raises:
    -------
    ValueError : If image or grid_size is invalid

    Example:
    --------
    >>> image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    >>> avg_colors = divide_into_grid_vectorized(image, (32, 32))
    >>> avg_colors.shape
    (1024, 3)
    """
    utils.validate_grid_size(grid_size)
    
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Image must be (H, W, 3), got shape {image.shape}")
    
    height, width = image.shape[:2]
    grid_h, grid_w = grid_size
    
    cell_height = height // grid_h
    cell_width = width // grid_w
    
    # Crop image to exact grid size
    image = image[:grid_h * cell_height, :grid_w * cell_width]
    
    # Reshape to separate grid cells: (grid_h, cell_h, grid_w, cell_w, 3)
    cells = image.reshape(grid_h, cell_height, grid_w, cell_width, 3)
    
    # Transpose to group cells: (grid_h, grid_w, cell_h, cell_w, 3)
    cells = cells.transpose(0, 2, 1, 3, 4)
    
    # Flatten grid dimensions: (grid_h * grid_w, cell_h, cell_w, 3)
    cells = cells.reshape(-1, cell_height, cell_width, 3)
    
    # Compute average colors for all cells at once: (n_cells, 3)
    avg_colors = np.mean(cells, axis=(1, 2), dtype=np.float32)
    
    return avg_colors


def reconstruct_from_tiles(
    selected_tiles: np.ndarray,
    grid_size: Tuple[int, int]
) -> np.ndarray:
    """
    Reconstruct full image from selected tiles.

    Parameters:
    -----------
    selected_tiles : np.ndarray
        Array of selected tiles, shape (n_cells, tile_h, tile_w, 3)
    grid_size : tuple of int
        Grid dimensions (grid_height, grid_width)

    Returns:
    --------
    np.ndarray : Reconstructed mosaic image

    Raises:
    -------
    ValueError : If dimensions are incompatible
    """
    utils.validate_grid_size(grid_size)
    
    grid_h, grid_w = grid_size
    n_cells = grid_h * grid_w
    
    if selected_tiles.shape[0] != n_cells:
        raise ValueError(
            f"Number of tiles ({selected_tiles.shape[0]}) doesn't match grid size ({n_cells})"
        )
    
    tile_h, tile_w = selected_tiles.shape[1:3]
    
    # Reshape tiles to grid format: (grid_h, grid_w, tile_h, tile_w, 3)
    mosaic_grid = selected_tiles.reshape(grid_h, grid_w, tile_h, tile_w, 3)
    
    # Transpose: (grid_h, tile_h, grid_w, tile_w, 3)
    mosaic_grid = mosaic_grid.transpose(0, 2, 1, 3, 4)
    
    # Reshape to final image: (grid_h * tile_h, grid_w * tile_w, 3)
    mosaic = mosaic_grid.reshape(grid_h * tile_h, grid_w * tile_w, 3)
    
    return mosaic.astype(np.uint8)
