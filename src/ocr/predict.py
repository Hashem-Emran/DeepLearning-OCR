
"""
OCR Prediction Module
Loads trained model and performs inference on images
"""

import torch
import numpy as np
from pathlib import Path
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ocr.model import create_model, CTCLabelConverter
from preprocessing.image_preprocess import ImagePreprocessor


class OCRPredictor:
    """OCR inference class"""
    
    def __init__(self, model_path: str, vocabulary_path: str = None, device: str = 'cuda'):
        """
        Initialize OCR predictor
        
        Args:
            model_path: Path to trained model checkpoint
            vocabulary_path: Path to vocabulary file (optional, extracted from checkpoint)
            device: Device to run inference on
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load checkpoint
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Extract vocabulary
        if 'vocabulary' in checkpoint:
            vocabulary = checkpoint['vocabulary']
        elif vocabulary_path:
            with open(vocabulary_path, 'r', encoding='utf-8') as f:
                vocabulary = f.read()
        else:
            raise ValueError("Vocabulary not found in checkpoint and no vocabulary_path provided")
        
        # Initialize converter
        self.converter = CTCLabelConverter(vocabulary)
        
        # Create and load model
        self.model = create_model(num_classes=self.converter.num_classes, hidden_size=256, num_lstm_layers=2)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Initialize preprocessor
        self.preprocessor = ImagePreprocessor(target_height=64, target_width=512)
        
        print(f"Model loaded successfully (Vocabulary size: {len(vocabulary)})")
    
    def predict_single(self, image_path: str, return_confidence: bool = False):
        """
        Predict text from an image. 
        Automatically detects if image is multi-line and handles segmentation.
        """
        # 1. Check image dimensions to decide if we need segmentation
        img = cv2.imread(image_path)
        if img is None:
            return ""
            
        h, w = img.shape[:2]
        # Multi-line detection: Traditional line (64x512) has AR ~8:1
        # If AR is less than 4:1, it's likely a full page/multi-line
        if (w / h) < 4.0:
            return self.predict_multi_line(image_path)

        # 2. Standard single line processing
        image = self.preprocessor.preprocess(image_path, training=False)
        image_tensor = torch.FloatTensor(image)
        if image_tensor.ndim == 2:
            image_tensor = image_tensor.unsqueeze(0)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(image_tensor)
            
        output = output.squeeze(1)
        probs = torch.exp(output)
        confidence, pred_indices = probs.max(1)
        pred_indices = pred_indices.cpu().numpy()
        pred_text = self.converter.decode(pred_indices)
        
        if return_confidence:
            return pred_text, confidence.mean().item()
        return pred_text

    def predict_multi_line(self, image_path: str):
        """Processes each line of a multi-line image separately."""
        line_images = self.preprocessor.segment_lines(image_path)
        if not line_images:
            return self.predict_single_fallback(image_path)
            
        results = []
        for line_img in line_images:
            image_tensor = torch.FloatTensor(line_img)
            if image_tensor.ndim == 2:
                image_tensor = image_tensor.unsqueeze(0)
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.model(image_tensor)
            
            output = output.squeeze(1)
            pred_indices = output.max(1)[1].cpu().numpy()
            pred_text = self.converter.decode(pred_indices)
            if pred_text.strip():
                results.append(pred_text.strip())
            
        return "\n".join(results)

    def predict_single_fallback(self, image_path: str):
        """Fallback for multi-line path if segmentation yields no results."""
        image = self.preprocessor.preprocess(image_path, training=False)
        image_tensor = torch.FloatTensor(image)
        if image_tensor.ndim == 2:
            image_tensor = image_tensor.unsqueeze(0)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(image_tensor)
        output = output.squeeze(1)
        pred_indices = output.max(1)[1].cpu().numpy()
        return self.converter.decode(pred_indices).strip()
    
    def predict_batch(self, image_paths: list, batch_size: int = 16):
        """
        Predict text from multiple images
        
        Args:
            image_paths: List of image paths
            batch_size: Batch size for inference
            
        Returns:
            List of predicted texts
        """
        predictions = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            
            # Preprocess batch
            images = []
            for path in batch_paths:
                image = self.preprocessor.preprocess(path, training=False)
                images.append(torch.FloatTensor(image))
            
            images = torch.stack(images).to(self.device)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(images)  # (seq_len, batch, num_classes)
            
            # Decode predictions
            outputs = outputs.permute(1, 0, 2)  # (batch, seq_len, num_classes)
            _, pred_indices = outputs.max(2)  # (batch, seq_len)
            
            for pred in pred_indices:
                pred_text = self.converter.decode(pred.cpu().numpy())
                predictions.append(pred_text)
        
        return predictions
    
    def predict_with_visualization(self, image_path: str):
        """
        Predict with detailed visualization info
        
        Args:
            image_path: Path to image
            
        Returns:
            Dictionary with prediction details
        """
        # Preprocess
        image = self.preprocessor.preprocess(image_path, training=False)
        image_tensor = torch.FloatTensor(image)
        
        # Ensure channel dimension exists (C, H, W)
        if image_tensor.ndim == 2:
            image_tensor = image_tensor.unsqueeze(0)
            
        # Add batch dimension (B, C, H, W)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            output = self.model(image_tensor)
        
        # Decode
        output = output.squeeze(1)
        probs = torch.exp(output)
        confidence, pred_indices = probs.max(1)
        
        pred_indices_np = pred_indices.cpu().numpy()
        pred_text = self.converter.decode(pred_indices_np)
        
        # Build detailed results
        result = {
            'predicted_text': pred_text,
            'average_confidence': confidence.mean().item(),
            'sequence_length': len(pred_indices_np),
            'character_confidences': [],
        }
        
        # Get per-character confidence
        prev_idx = None
        for idx, conf in zip(pred_indices_np, confidence.cpu().numpy()):
            if idx == 0 or idx == prev_idx:  # Skip blanks and repeats
                continue
            char = self.converter.idx_to_char.get(idx, '')
            result['character_confidences'].append({
                'character': char,
                'confidence': float(conf)
            })
            prev_idx = idx
        
        return result


def predict_from_cli():
    """Command-line interface for prediction"""
    import argparse
    
    parser = argparse.ArgumentParser(description="OCR Prediction")
    parser.add_argument('--model', required=True, help='Path to model checkpoint')
    parser.add_argument('--image', required=True, help='Path to image file')
    parser.add_argument('--vocab', default=None, help='Path to vocabulary file')
    parser.add_argument('--device', default='cuda', help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = OCRPredictor(
        model_path=args.model,
        vocabulary_path=args.vocab,
        device=args.device
    )
    
    # Predict
    print(f"\nProcessing image: {args.image}")
    result = predictor.predict_with_visualization(args.image)
    
    print(f"\nPredicted Text:")
    print(result['predicted_text'])
    print(f"\nAverage Confidence: {result['average_confidence']:.4f}")
    print(f"Sequence Length: {result['sequence_length']}")


if __name__ == "__main__":
    # Example usage
    import os
    
    # Paths (update these)
    MODEL_PATH = "../../models/checkpoints/best_model.pth"
    IMAGE_PATH = "../../data/images/block_0.jpg"
    
    if os.path.exists(MODEL_PATH) and os.path.exists(IMAGE_PATH):
        # Initialize predictor
        predictor = OCRPredictor(model_path=MODEL_PATH)
        
        # Single prediction
        text, confidence = predictor.predict_single(IMAGE_PATH, return_confidence=True)
        print(f"Predicted: {text}")
        print(f"Confidence: {confidence:.4f}")
        
        # Detailed prediction
        result = predictor.predict_with_visualization(IMAGE_PATH)
        print(f"\nDetailed result: {result}")
    else:
        print("Model or image not found. Running CLI mode...")
        predict_from_cli()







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

Preprocessing Pipeline:
1. Grayscale conversion
2. Gaussian blur (optional, mode-dependent)
3. Adaptive thresholding
4. Morphological opening (optional, mode-dependent)
5. Smart resize with aspect-ratio preservation and padding

Author: Deep Learning Project Team
Date: 2026-02-04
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
        
        # Normalize and expand dims to match model expectation (1, H, W) float
        normalized = processed.astype(np.float32) / 255.0
        # If needed, can return just normalized or as before.
        # predict.py expects ndarray. dims are handled in predict.py (unsqueeze)
        return normalized
    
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
