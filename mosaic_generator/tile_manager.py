"""
Tile management for mosaic generation.

This module handles tile loading, caching, and feature extraction.
"""

import numpy as np
from PIL import Image
import os
from pathlib import Path
from typing import Tuple, Optional
from . import config
from . import utils


class TileManager:
    """
    Manages tile loading, caching, and feature extraction.

    This class handles all tile-related operations including loading tiles
    from disk, caching them in memory, computing tile features, and providing
    resized tiles on demand.

    Attributes:
    -----------
    tile_directory : Path
        Path to directory containing tile images
    tiles : np.ndarray
        Cached tiles at base size (n_tiles, tile_h, tile_w, 3)
    tile_colors : np.ndarray
        Precomputed average colors for tiles (n_tiles, 3)
    resize_cache : dict
        Cache for resized tiles at different dimensions

    Example:
    --------
    >>> manager = TileManager('tiles/')
    >>> manager.num_tiles
    12
    >>> tiles = manager.get_tiles(16, 16)
    >>> tiles.shape
    (12, 16, 16, 3)
    """

    def __init__(
        self,
        tile_directory: str,
        tile_size: Tuple[int, int] = config.DEFAULT_TILE_SIZE
    ):
        """
        Initialize TileManager with tile directory.

        Parameters:
        -----------
        tile_directory : str
            Path to directory containing tile images
        tile_size : tuple of int, optional
            Size to load tiles at (height, width)

        Raises:
        -------
        ValueError : If tile directory is invalid
        """
        self.tile_directory = utils.validate_tile_directory(tile_directory)
        self.tile_size = tile_size
        self.tiles = None
        self.tile_colors = None
        self.resize_cache = {}
        
        self._load_tiles()

    def _load_tiles(self) -> None:
        """Load all tiles from directory and compute features."""
        if not self.tile_directory.exists():
            print(f"Tile directory not found. Creating sample tiles...")
            self._create_sample_tiles()
        
        tile_files = [
            f for f in self.tile_directory.iterdir()
            if f.suffix.lower() in config.VALID_IMAGE_EXTENSIONS
        ]
        
        if not tile_files:
            print("No tiles found. Creating sample tiles...")
            self._create_sample_tiles()
            tile_files = [
                f for f in self.tile_directory.iterdir()
                if f.suffix.lower() in config.VALID_IMAGE_EXTENSIONS
            ]
        
        tiles_list = []
        tile_colors_list = []
        
        for tile_file in sorted(tile_files):
            try:
                tile = Image.open(tile_file)
                tile = utils.convert_to_rgb(tile)
                tile = tile.resize(self.tile_size, Image.BILINEAR)
                tile_array = np.array(tile, dtype=np.uint8)
                
                tiles_list.append(tile_array)
                
                # Compute average color
                avg_color = np.mean(tile_array, axis=(0, 1), dtype=np.float32)
                tile_colors_list.append(avg_color)
                
            except Exception as e:
                print(f"Warning: Could not load {tile_file}: {e}")
        
        if not tiles_list:
            raise ValueError(f"No valid tiles found in {self.tile_directory}")
        
        self.tiles = np.array(tiles_list, dtype=np.uint8)
        self.tile_colors = np.array(tile_colors_list, dtype=np.float32)

    def _create_sample_tiles(self) -> None:
        """Create sample colored tiles if no tiles are provided."""
        os.makedirs(self.tile_directory, exist_ok=True)
        
        for i, color in enumerate(config.SAMPLE_TILE_COLORS):
            tile = np.full((*self.tile_size, 3), color, dtype=np.uint8)
            img = Image.fromarray(tile)
            img.save(self.tile_directory / f'tile_{i:02d}.png')

    @property
    def num_tiles(self) -> int:
        """Return number of loaded tiles."""
        return len(self.tiles) if self.tiles is not None else 0

    def get_tiles(
        self,
        height: int,
        width: int,
        use_cache: bool = config.CACHE_RESIZED_TILES
    ) -> np.ndarray:
        """
        Get tiles resized to specified dimensions.

        Parameters:
        -----------
        height : int
            Target tile height
        width : int
            Target tile width
        use_cache : bool, optional
            Whether to use caching for resized tiles

        Returns:
        --------
        np.ndarray : Resized tiles, shape (n_tiles, height, width, 3)

        Example:
        --------
        >>> manager = TileManager('tiles/')
        >>> tiles = manager.get_tiles(16, 16)
        >>> tiles.shape
        (12, 16, 16, 3)
        """
        cache_key = (height, width)
        
        # Check cache
        if use_cache and cache_key in self.resize_cache:
            return self.resize_cache[cache_key]
        
        # If requested size matches base size, return original tiles
        if height == self.tile_size[0] and width == self.tile_size[1]:
            return self.tiles
        
        # Resize tiles
        resized_tiles = np.zeros(
            (self.num_tiles, height, width, 3),
            dtype=np.uint8
        )
        
        for i, tile in enumerate(self.tiles):
            resized = Image.fromarray(tile).resize((width, height), Image.BILINEAR)
            resized_tiles[i] = np.array(resized)
        
        # Cache if enabled
        if use_cache:
            self.resize_cache[cache_key] = resized_tiles
        
        return resized_tiles

    def get_tile_colors(self) -> np.ndarray:
        """
        Get precomputed average colors for all tiles.

        Returns:
        --------
        np.ndarray : Tile colors, shape (n_tiles, 3)
        """
        return self.tile_colors

    def find_best_matches(self, target_colors: np.ndarray) -> np.ndarray:
        """
        Find best matching tiles for target colors using vectorized operations.

        Parameters:
        -----------
        target_colors : np.ndarray
            Target colors to match, shape (n_targets, 3)

        Returns:
        --------
        np.ndarray : Indices of best matching tiles, shape (n_targets,)

        Example:
        --------
        >>> manager = TileManager('tiles/')
        >>> colors = np.array([[255, 0, 0], [0, 255, 0]])
        >>> indices = manager.find_best_matches(colors)
        >>> indices.shape
        (2,)
        """
        # Compute distances between all target colors and tile colors
        # Broadcasting: (n_targets, 1, 3) - (1, n_tiles, 3) = (n_targets, n_tiles, 3)
        diff = target_colors[:, np.newaxis, :] - self.tile_colors[np.newaxis, :, :]
        
        # Squared Euclidean distance (faster than computing sqrt)
        distances = np.sum(diff ** 2, axis=2)
        
        # Find index of minimum distance for each target
        best_indices = np.argmin(distances, axis=1)
        
        return best_indices

    def clear_cache(self) -> None:
        """Clear the resize cache to free memory."""
        self.resize_cache.clear()
