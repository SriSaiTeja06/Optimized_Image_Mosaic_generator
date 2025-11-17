"""
Unit tests for mosaic generator.

Run with: python -m pytest tests/
"""

import numpy as np
from PIL import Image
import pytest

from mosaic_generator import TileManager, MosaicBuilder
from mosaic_generator import compute_mse, preprocess_image


def test_tile_manager_initialization():
    """Test TileManager initialization."""
    manager = TileManager('tiles/')
    assert manager.num_tiles > 0
    assert manager.tiles is not None
    assert manager.tile_colors is not None


def test_tile_manager_get_tiles():
    """Test tile retrieval at different sizes."""
    manager = TileManager('tiles/')
    
    # Get tiles at different sizes
    tiles_16 = manager.get_tiles(16, 16)
    tiles_32 = manager.get_tiles(32, 32)
    
    assert tiles_16.shape[1:3] == (16, 16)
    assert tiles_32.shape[1:3] == (32, 32)
    assert tiles_16.shape[0] == tiles_32.shape[0]  # Same number of tiles


def test_tile_manager_find_matches():
    """Test tile matching."""
    manager = TileManager('tiles/')
    
    # Test with red and blue colors
    colors = np.array([[255, 0, 0], [0, 0, 255]], dtype=np.float32)
    indices = manager.find_best_matches(colors)
    
    assert len(indices) == 2
    assert all(0 <= idx < manager.num_tiles for idx in indices)


def test_mosaic_builder_initialization():
    """Test MosaicBuilder initialization."""
    manager = TileManager('tiles/')
    builder = MosaicBuilder(manager, grid_size=(32, 32))
    
    assert builder.grid_size == (32, 32)
    assert builder.target_size == 512


def test_mosaic_creation():
    """Test mosaic generation."""
    manager = TileManager('tiles/')
    builder = MosaicBuilder(manager, grid_size=(16, 16))
    
    # Create test image
    test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    # Generate mosaic
    mosaic = builder.create_mosaic(test_img)
    
    assert mosaic.shape == (512, 512, 3)
    assert mosaic.dtype == np.uint8


def test_mosaic_with_stats():
    """Test mosaic generation with statistics."""
    manager = TileManager('tiles/')
    builder = MosaicBuilder(manager, grid_size=(32, 32))
    
    test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    mosaic, stats = builder.create_mosaic(test_img, return_stats=True)
    
    assert 'processing_time' in stats
    assert 'grid_size' in stats
    assert 'num_cells' in stats
    assert stats['num_cells'] == 32 * 32


def test_compute_similarity():
    """Test similarity computation."""
    manager = TileManager('tiles/')
    builder = MosaicBuilder(manager, grid_size=(16, 16))
    
    test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    mosaic = builder.create_mosaic(test_img)
    
    mse = builder.compute_similarity(test_img, mosaic, metric='mse')
    psnr = builder.compute_similarity(test_img, mosaic, metric='psnr')
    
    assert isinstance(mse, float)
    assert isinstance(psnr, float)
    assert mse >= 0
    assert psnr > 0


def test_preprocess_image():
    """Test image preprocessing."""
    test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    processed = preprocess_image(test_img, target_size=256)
    
    assert processed.shape == (256, 256, 3)
    assert processed.dtype == np.uint8


def test_mse_metric():
    """Test MSE computation."""
    img1 = np.zeros((100, 100, 3), dtype=np.uint8)
    img2 = np.ones((100, 100, 3), dtype=np.uint8)
    
    mse = compute_mse(img1, img2)
    
    assert isinstance(mse, float)
    assert mse > 0


def test_grid_size_validation():
    """Test grid size validation."""
    manager = TileManager('tiles/')
    
    # Valid grid size
    builder = MosaicBuilder(manager, grid_size=(32, 32))
    assert builder.grid_size == (32, 32)
    
    # Invalid grid size should raise error
    with pytest.raises(ValueError):
        MosaicBuilder(manager, grid_size=(2, 2))  # Too small


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
