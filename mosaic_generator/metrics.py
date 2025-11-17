"""
Similarity metrics for comparing images.

This module provides functions to compute various similarity metrics
between original and mosaic images.
"""

import numpy as np
from typing import Union
from PIL import Image
from . import utils


def compute_mse(
    image1: Union[np.ndarray, Image.Image],
    image2: Union[np.ndarray, Image.Image]
) -> float:
    """
    Compute Mean Squared Error between two images.

    MSE measures the average squared difference between pixel values.
    Lower values indicate more similar images (0 = identical).

    Parameters:
    -----------
    image1 : np.ndarray or PIL.Image
        First image
    image2 : np.ndarray or PIL.Image
        Second image

    Returns:
    --------
    float : MSE value

    Raises:
    -------
    ValueError : If images have different shapes

    Example:
    --------
    >>> img1 = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    >>> img2 = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    >>> mse = compute_mse(img1, img2)
    >>> mse > 0
    True
    """
    arr1 = utils.ensure_array(image1).astype(np.float32)
    arr2 = utils.ensure_array(image2).astype(np.float32)
    
    if arr1.shape != arr2.shape:
        raise ValueError(
            f"Images must have same shape. Got {arr1.shape} and {arr2.shape}"
        )
    
    mse = np.mean((arr1 - arr2) ** 2)
    return float(mse)


def compute_psnr(
    image1: Union[np.ndarray, Image.Image],
    image2: Union[np.ndarray, Image.Image],
    max_pixel_value: float = 255.0
) -> float:
    """
    Compute Peak Signal-to-Noise Ratio between two images.

    PSNR is expressed in decibels (dB). Higher values indicate
    more similar images.

    Parameters:
    -----------
    image1 : np.ndarray or PIL.Image
        First image
    image2 : np.ndarray or PIL.Image
        Second image
    max_pixel_value : float, optional
        Maximum possible pixel value (default: 255.0)

    Returns:
    --------
    float : PSNR value in dB

    Example:
    --------
    >>> img1 = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    >>> img2 = img1.copy()
    >>> psnr = compute_psnr(img1, img2)
    >>> psnr
    inf
    """
    mse = compute_mse(image1, image2)
    
    if mse == 0:
        return float('inf')
    
    psnr = 20 * np.log10(max_pixel_value / np.sqrt(mse))
    return float(psnr)


def compute_mae(
    image1: Union[np.ndarray, Image.Image],
    image2: Union[np.ndarray, Image.Image]
) -> float:
    """
    Compute Mean Absolute Error between two images.

    MAE measures the average absolute difference between pixel values.
    Lower values indicate more similar images (0 = identical).

    Parameters:
    -----------
    image1 : np.ndarray or PIL.Image
        First image
    image2 : np.ndarray or PIL.Image
        Second image

    Returns:
    --------
    float : MAE value

    Raises:
    -------
    ValueError : If images have different shapes
    """
    arr1 = utils.ensure_array(image1).astype(np.float32)
    arr2 = utils.ensure_array(image2).astype(np.float32)
    
    if arr1.shape != arr2.shape:
        raise ValueError(
            f"Images must have same shape. Got {arr1.shape} and {arr2.shape}"
        )
    
    mae = np.mean(np.abs(arr1 - arr2))
    return float(mae)


def compute_similarity_score(
    image1: Union[np.ndarray, Image.Image],
    image2: Union[np.ndarray, Image.Image],
    metric: str = 'mse'
) -> float:
    """
    Compute similarity score between two images using specified metric.

    Parameters:
    -----------
    image1 : np.ndarray or PIL.Image
        First image
    image2 : np.ndarray or PIL.Image
        Second image
    metric : str, optional
        Metric to use ('mse', 'psnr', 'mae'), default: 'mse'

    Returns:
    --------
    float : Similarity score

    Raises:
    -------
    ValueError : If metric is not recognized

    Example:
    --------
    >>> img1 = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    >>> img2 = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    >>> score = compute_similarity_score(img1, img2, metric='mse')
    >>> isinstance(score, float)
    True
    """
    metric = metric.lower()
    
    if metric == 'mse':
        return compute_mse(image1, image2)
    elif metric == 'psnr':
        return compute_psnr(image1, image2)
    elif metric == 'mae':
        return compute_mae(image1, image2)
    else:
        raise ValueError(
            f"Unknown metric: {metric}. Choose from 'mse', 'psnr', 'mae'"
        )
