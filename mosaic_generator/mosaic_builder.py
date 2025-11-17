"""
Main mosaic construction logic.

This module contains the MosaicBuilder class that orchestrates
the mosaic generation process.
"""

import numpy as np
from PIL import Image
from typing import Union, Tuple, Optional
import time

from . import config
from . import utils
from .tile_manager import TileManager
from .image_processor import preprocess_image, divide_into_grid_vectorized, reconstruct_from_tiles
from .metrics import compute_similarity_score


class MosaicBuilder:
    """
    Main class for building image mosaics.

    This class coordinates the mosaic generation process by using
    a TileManager for tiles and image processing functions for
    grid operations.

    Attributes:
    -----------
    tile_manager : TileManager
        Manager for tile operations
    grid_size : tuple of int
        Grid dimensions (height, width)
    target_size : int
        Target size for preprocessing images

    Example:
    --------
    >>> from mosaic_generator import TileManager, MosaicBuilder
    >>> manager = TileManager('tiles/')
    >>> builder = MosaicBuilder(manager, grid_size=(32, 32))
    >>> mosaic = builder.create_mosaic(input_image)
    """

    def __init__(
        self,
        tile_manager: TileManager,
        grid_size: Tuple[int, int] = config.DEFAULT_GRID_SIZE,
        target_size: int = config.DEFAULT_TARGET_SIZE
    ):
        """
        Initialize MosaicBuilder.

        Parameters:
        -----------
        tile_manager : TileManager
            Tile manager instance
        grid_size : tuple of int, optional
            Grid dimensions (height, width)
        target_size : int, optional
            Target size for image preprocessing

        Raises:
        -------
        TypeError : If tile_manager is not TileManager instance
        ValueError : If grid_size or target_size is invalid
        """
        if not isinstance(tile_manager, TileManager):
            raise TypeError("tile_manager must be TileManager instance")
        
        utils.validate_grid_size(grid_size)
        
        if target_size < config.MIN_IMAGE_SIZE or target_size > config.MAX_IMAGE_SIZE:
            raise ValueError(
                f"Target size must be between {config.MIN_IMAGE_SIZE} and {config.MAX_IMAGE_SIZE}"
            )
        
        self.tile_manager = tile_manager
        self.grid_size = grid_size
        self.target_size = target_size

    def create_mosaic(
        self,
        image: Union[np.ndarray, Image.Image],
        return_stats: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
        """
        Create mosaic from input image.

        This method performs the complete mosaic generation pipeline:
        1. Preprocess image
        2. Divide into grid and compute average colors
        3. Find best matching tiles
        4. Reconstruct final mosaic

        Parameters:
        -----------
        image : np.ndarray or PIL.Image
            Input image
        return_stats : bool, optional
            Whether to return statistics, default: False

        Returns:
        --------
        np.ndarray : Mosaic image
        or
        tuple : (mosaic_image, stats_dict) if return_stats=True

        Raises:
        -------
        ValueError : If image is invalid

        Example:
        --------
        >>> builder = MosaicBuilder(tile_manager, grid_size=(32, 32))
        >>> mosaic = builder.create_mosaic(input_image)
        >>> mosaic.shape
        (512, 512, 3)
        """
        start_time = time.time()
        
        # Validate and preprocess image
        utils.validate_image(image)
        processed = preprocess_image(image, self.target_size)
        
        # Get dimensions
        height, width = processed.shape[:2]
        grid_h, grid_w = self.grid_size
        cell_height = height // grid_h
        cell_width = width // grid_w
        
        # Divide into grid and compute average colors
        avg_colors = divide_into_grid_vectorized(processed, self.grid_size)
        
        # Find best matching tiles
        tile_indices = self.tile_manager.find_best_matches(avg_colors)
        
        # Get tiles at appropriate size
        tiles = self.tile_manager.get_tiles(cell_height, cell_width)
        
        # Select matched tiles
        selected_tiles = tiles[tile_indices]
        
        # Reconstruct mosaic
        mosaic = reconstruct_from_tiles(selected_tiles, self.grid_size)
        
        if return_stats:
            elapsed_time = time.time() - start_time
            stats = {
                'processing_time': elapsed_time,
                'grid_size': self.grid_size,
                'num_cells': grid_h * grid_w,
                'num_tiles_used': self.tile_manager.num_tiles,
                'image_size': (height, width),
                'cell_size': (cell_height, cell_width)
            }
            return mosaic, stats
        
        return mosaic

    def compute_similarity(
        self,
        original: Union[np.ndarray, Image.Image],
        mosaic: Union[np.ndarray, Image.Image],
        metric: str = 'mse'
    ) -> float:
        """
        Compute similarity between original and mosaic images.

        Parameters:
        -----------
        original : np.ndarray or PIL.Image
            Original image
        mosaic : np.ndarray or PIL.Image
            Mosaic image
        metric : str, optional
            Similarity metric ('mse', 'psnr', 'mae'), default: 'mse'

        Returns:
        --------
        float : Similarity score

        Example:
        --------
        >>> similarity = builder.compute_similarity(original, mosaic, metric='mse')
        >>> similarity >= 0
        True
        """
        # Ensure both images are same size
        original_processed = preprocess_image(original, self.target_size)
        mosaic_arr = utils.ensure_array(mosaic)
        
        return compute_similarity_score(original_processed, mosaic_arr, metric)

    def set_grid_size(self, grid_size: Tuple[int, int]) -> None:
        """
        Update grid size.

        Parameters:
        -----------
        grid_size : tuple of int
            New grid dimensions (height, width)

        Raises:
        -------
        ValueError : If grid_size is invalid
        """
        utils.validate_grid_size(grid_size)
        self.grid_size = grid_size

    def set_target_size(self, target_size: int) -> None:
        """
        Update target image size.

        Parameters:
        -----------
        target_size : int
            New target size

        Raises:
        -------
        ValueError : If target_size is invalid
        """
        if target_size < config.MIN_IMAGE_SIZE or target_size > config.MAX_IMAGE_SIZE:
            raise ValueError(
                f"Target size must be between {config.MIN_IMAGE_SIZE} and {config.MAX_IMAGE_SIZE}"
            )
        self.target_size = target_size
