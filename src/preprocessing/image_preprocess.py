"""
Image Preprocessing Module for Handwritten OCR (Enhanced)
=========================================================
This module handles image preprocessing using OpenCV to prepare
handwritten algorithm images for OCR recognition.

Enhanced Features:
- Aspect-ratio preserving resize with padding
- Multiple preprocessing modes (normal, robust)
- Morphological operations for noise reduction
- Configurable parameters
- Automated line segmentation

Preprocessing Pipeline:
1. Grayscale conversion
2. Gaussian blur (optional, mode-dependent)
3. Adaptive thresholding
4. Morphological opening (optional, mode-dependent)
5. Smart resize with aspect-ratio preservation and padding

Author: Deep Learning Project Team
Date: 2026-02-14
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os


# ============================================================================
# CONFIGURATION SECTION
# ============================================================================

class PreprocessConfig:
    """
    Configuration class for preprocessing parameters.
    Centralized configuration makes it easy to tune preprocessing.
    """
    def __init__(self, mode="normal"):
        """
        Initialize preprocessing configuration.
        
        Args:
            mode: Preprocessing mode - "normal", "robust", or "legacy"
                  - normal: faster, good for clean images
                  - robust: slower, better for noisy images
                  - legacy: Matches training (Otsu)
        """
        # Target output dimensions
        self.target_height = 64  # Modified to 64 to match trained model
        self.target_width = 512
        
        # Preprocessing mode
        self.mode = mode
        
        # Gaussian blur parameters
        self.blur_kernel = (5, 5)
        self.apply_blur = (mode == "robust")  # Only in robust mode
        
        # Adaptive thresholding parameters
        self.threshold_block_size = 11  # Must be odd
        self.threshold_c = 2
        self.use_otsu = (mode == "legacy") # Use Otsu for training match
        
        # Morphological operations (noise reduction)
        self.apply_morphology = (mode == "robust" or mode == "legacy")
        self.morph_kernel_size = (2, 2)  # Small kernel to preserve text
        self.use_median_blur = (mode == "legacy")
        
        # Padding color (0 = black, 255 = white)
        # Legacy mode (Otsu) uses white background (255)
        # Normal/Robust (Adaptive INV) uses black background (0)
        self.pad_value = 255 if mode == "legacy" else 0
        
    def __repr__(self):
        return (f"PreprocessConfig(mode={self.mode}, "
                f"target_size=({self.target_height}, {self.target_width}), "
                f"blur={self.apply_blur}, morphology={self.apply_morphology})")


# ============================================================================
# PREPROCESSING FUNCTIONS
# ============================================================================

def resize_and_pad(image, target_height, target_width, pad_value=0):
    """
    Resize image while preserving aspect ratio, then pad to target size.
    
    This prevents text distortion that occurs with naive resizing.
    Algorithm:
    1. Calculate scale factor to fit target_height
    2. Resize with aspect ratio preserved
    3. If width > target_width, rescale to fit width
    4. If width < target_width, pad right side with black pixels
    
    Args:
        image: Input image (grayscale or color)
        target_height: Target height in pixels
        target_width: Target width in pixels
        pad_value: Value for padding (0=black, 255=white)
        
    Returns:
        numpy.ndarray: Resized and padded image of shape (target_height, target_width)
    """
    h, w = image.shape[:2]
    
    # Step 1: Resize to target height while preserving aspect ratio
    scale = target_height / h
    new_width = int(w * scale)
    new_height = target_height
    
    # Resize with aspect ratio preserved
    resized = cv2.resize(image, (new_width, new_height), 
                        interpolation=cv2.INTER_AREA)
    
    # Step 2: Handle width
    if new_width > target_width:
        # Image is too wide - rescale to fit target_width
        scale = target_width / new_width
        final_width = target_width
        final_height = int(new_height * scale)
        resized = cv2.resize(resized, (final_width, final_height),
                           interpolation=cv2.INTER_AREA)
        
        # Vertically center if height < target_height
        if final_height < target_height:
            pad_top = (target_height - final_height) // 2
            pad_bottom = target_height - final_height - pad_top
            
            if len(resized.shape) == 2:
                resized = cv2.copyMakeBorder(resized, pad_top, pad_bottom, 0, 0,
                                            cv2.BORDER_CONSTANT, value=pad_value)
            else:
                resized = cv2.copyMakeBorder(resized, pad_top, pad_bottom, 0, 0,
                                            cv2.BORDER_CONSTANT, value=[pad_value]*3)
    
    elif new_width < target_width:
        # Image is narrower than target - pad right side
        pad_right = target_width - new_width
        
        if len(resized.shape) == 2:
            # Grayscale image
            resized = cv2.copyMakeBorder(resized, 0, 0, 0, pad_right,
                                        cv2.BORDER_CONSTANT, value=pad_value)
        else:
            # Color image
            resized = cv2.copyMakeBorder(resized, 0, 0, 0, pad_right,
                                        cv2.BORDER_CONSTANT, value=[pad_value]*3)
    
    return resized


def apply_morphological_opening(image, kernel_size=(2, 2)):
    """
    Apply morphological opening to reduce noise.
    
    Opening = Erosion followed by Dilation
    - Removes small white noise (isolated pixels)
    - Preserves larger structures (characters)
    
    Args:
        image: Binary image (0 or 255)
        kernel_size: Size of morphological kernel
        
    Returns:
        numpy.ndarray: Denoised image
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
    return opened


def deskew_image(image):
    """
    Placeholder for image deskewing/rotation correction.
    
    TODO: Implement deskewing if needed for tilted handwritten images
    - Detect text orientation using Hough transform or moments
    - Rotate image to correct orientation
    - Apply perspective correction if needed
    
    Args:
        image: Input image
        
    Returns:
        numpy.ndarray: Deskewed image (currently returns original)
    """
    # Placeholder - return original image
    # Future enhancement: implement skew detection and correction
    return image


def preprocess_image(image, config):
    """
    Complete preprocessing pipeline with configurable steps.
    
    Pipeline:
    1. Convert to grayscale
    2. Optional: Apply Gaussian blur (robust mode)
    3. Apply adaptive thresholding OR Otsu
    4. Optional: Apply morphological opening (robust mode)
    5. Resize with aspect ratio preservation and padding
    
    Args:
        image: Input image (BGR or grayscale)
        config: PreprocessConfig object with parameters
        
    Returns:
        numpy.ndarray: Preprocessed image of shape (target_height, target_width)
    """
    # Step 1: Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Step 2: Optional Gaussian blur (noise reduction)
    if config.apply_blur:
        gray = cv2.GaussianBlur(gray, config.blur_kernel, 0)
    
    # Step 3: Thresholding (binarization)
    if hasattr(config, 'use_otsu') and config.use_otsu:
        # Otsu thresholding (Training match)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        # Adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,  # Text becomes white on black
            config.threshold_block_size,
            config.threshold_c
        )
    
    # Step 4: Optional morphological opening / Median blur
    if config.apply_morphology:
        if hasattr(config, 'use_median_blur') and config.use_median_blur:
             # Legacy/Training match cleanup
            kernel = np.ones(config.morph_kernel_size, np.uint8)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            thresh = cv2.medianBlur(thresh, 3)
        else:
            thresh = apply_morphological_opening(thresh, config.morph_kernel_size)
    
    # Step 5: Resize with aspect ratio preservation and padding
    processed = resize_and_pad(thresh, config.target_height, 
                               config.target_width, config.pad_value)
    
    return processed


# ============================================================================
# LEGACY CLASS (for backward compatibility)
# ============================================================================

class ImagePreprocessor:
    """
    Legacy wrapper class for backward compatibility.
    New code should use preprocess_image() function directly.
    """
    
    def __init__(self, target_height=64, target_width=512, target_size=None, blur_kernel=(5, 5), 
                 threshold_block_size=11, threshold_c=2, mode="legacy"):
        """
        Initialize with legacy parameters.
        Adjusted defaults to match trained model (legacy mode).
        """
        self.config = PreprocessConfig(mode=mode)
        
        # Handle both old and new initialization styles
        if target_size:
             self.config.target_height = target_size[0]
             self.config.target_width = target_size[1]
        else:
             self.config.target_height = target_height
             self.config.target_width = target_width
             
        self.config.blur_kernel = blur_kernel
        self.config.threshold_block_size = threshold_block_size
        self.config.threshold_c = threshold_c
        
    def load_image(self, image_path):
        """Load an image from disk."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        return image
    
    def preprocess(self, image_path, training=False):
        """Preprocess an image from path. Returns normalized image for model."""
        original = self.load_image(image_path)
        processed = preprocess_image(original, self.config)
        
        # Normalize to [0, 1] float
        normalized = processed.astype(np.float32) / 255.0
        return normalized

    def segment_lines(self, image_path):
        """
        Segment a multi-line image into individual line images.
        Uses horizontal projection profile to find gaps between lines.
        """
        image = self.load_image(image_path)
        
        # 1. Preprocess to binary (Otsu/Training style)
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # For segmentation, we want black text on white background (Otsu)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # 2. Horizontal projection profile
        horizontal_projection = np.sum(thresh, axis=1)
        
        # 3. Find line boundaries
        # A row is part of a line if it has ink (sum > 0)
        # We add some tolerance
        ink_pixels_threshold = 5 * 255 # at least 5 pixels of ink
        is_ink = horizontal_projection > ink_pixels_threshold
        
        # Find continuous blocks of ink
        upper_bounds = []
        lower_bounds = []
        
        in_line = False
        for i, val in enumerate(is_ink):
            if not in_line and val:
                upper_bounds.append(max(0, i - 2)) # Padding top
                in_line = True
            elif in_line and not val:
                lower_bounds.append(min(len(is_ink), i + 2)) # Padding bottom
                in_line = False
        
        if in_line: # Handle line at the bottom
            lower_bounds.append(len(is_ink))
            
        # 4. Extract lines and preprocess each
        line_images = []
        for upper, lower in zip(upper_bounds, lower_bounds):
            # Filter out very thin noise lines
            if (lower - upper) < 5:
                continue
                
            line_crop = image[upper:lower, :]
            # Preprocess each line using standard pipeline
            processed_line = preprocess_image(line_crop, self.config)
            normalized_line = processed_line.astype(np.float32) / 255.0
            line_images.append(normalized_line)
            
        # If no lines found, return empty list or fallback to whole image
        return line_images
    
    def preprocess_with_steps(self, image_path):
         """
         Return intermediate steps for visualization (Required by app.py).
         Re-implements steps since preprocess_image encapsulates them.
         """
         image = self.load_image(image_path)
         original = image.copy()
         
         # 1. Grayscale
         if len(image.shape) == 3:
             gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
         else:
             gray = image.copy()
             
         # 2. Threshold
         if hasattr(self.config, 'use_otsu') and self.config.use_otsu:
             _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
         else:
             thresh = cv2.adaptiveThreshold(
                 gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 
                 self.config.threshold_block_size, self.config.threshold_c
             )
         
         # 3. Resize
         resized = resize_and_pad(thresh, self.config.target_height, 
                                  self.config.target_width, self.config.pad_value)
         
         return {
             'original': original,
             'grayscale': gray,
             'threshold': thresh,
             'resized': resized
         }

    def visualize(self, original, processed, title="Image Preprocessing"):
        """Display original and preprocessed images side by side."""
        visualize_comparison(original, processed, title)


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def visualize_comparison(original, processed, title="Image Preprocessing"):
    """
    Display original and preprocessed images side by side.
    
    Args:
        original: Original input image
        processed: Preprocessed output image
        title: Title for the visualization
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Display original image
    if len(original.shape) == 3:
        axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    else:
        axes[0].imshow(original, cmap='gray')
    axes[0].set_title(f'Original ({original.shape[1]}×{original.shape[0]})')
    axes[0].axis('off')
    
    # Display preprocessed image
    axes[1].imshow(processed, cmap='gray')
    axes[1].set_title(f'Preprocessed ({processed.shape[1]}×{processed.shape[0]})')
    axes[1].axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def visualize_modes_comparison(image_path, config_normal, config_robust):
    """
    Compare normal and robust preprocessing modes side by side.
    
    Args:
        image_path: Path to input image
        config_normal: Config for normal mode
        config_robust: Config for robust mode
    """
    # Load image
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    original = cv2.imread(image_path)
    if original is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Process with both modes
    processed_normal = preprocess_image(original, config_normal)
    processed_robust = preprocess_image(original, config_robust)
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Original
    if len(original.shape) == 3:
        axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    else:
        axes[0].imshow(original, cmap='gray')
    axes[0].set_title(f'Original\n({original.shape[1]}×{original.shape[0]})')
    axes[0].axis('off')
    
    # Normal mode
    axes[1].imshow(processed_normal, cmap='gray')
    axes[1].set_title(f'Normal Mode\n({processed_normal.shape[1]}×{processed_normal.shape[0]})')
    axes[1].axis('off')
    
    # Robust mode
    axes[2].imshow(processed_robust, cmap='gray')
    axes[2].set_title(f'Robust Mode\n({processed_robust.shape[1]}×{processed_robust.shape[0]})')
    axes[2].axis('off')
    
    plt.suptitle('Preprocessing Modes Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

