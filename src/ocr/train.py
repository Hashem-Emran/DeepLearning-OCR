"""
Training Script for OCR Model
Optimized for Kaggle GPU training with CTC loss
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import os
from tqdm import tqdm
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ocr.model import create_model, CTCLabelConverter
from preprocessing.image_preprocess import ImagePreprocessor


class AlgorithmDataset(Dataset):
    """Dataset class for handwritten algorithms"""
    
    def __init__(self, csv_path, img_dir, converter, preprocessor, max_length=200):
        """
        Initialize dataset
        
        Args:
            csv_path: Path to labels CSV file
            img_dir: Directory containing images
            converter: CTCLabelConverter instance
            preprocessor: ImagePreprocessor instance
            max_length: Maximum sequence length
        """
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.converter = converter
        self.preprocessor = preprocessor
        self.max_length = max_length
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """Get single item"""
        row = self.df.iloc[idx]
        img_name = row['file_name']
        text = str(row['text'])
        
        # Load and preprocess image
        img_path = os.path.join(self.img_dir, img_name)
        image = self.preprocessor.preprocess(img_path, training=True)
        image = torch.FloatTensor(image)
        
        # Encode text
        label = self.converter.encode(text)
        label_length = len(label)
        
        # Clip to max length
        if label_length > self.max_length:
            label = label[:self.max_length]
            label_length = self.max_length
        
        return image, torch.LongTensor(label), label_length, text


def collate_fn(batch):
    """
    Custom collate function for variable-length sequences
    
    Args:
        batch: List of (image, label, label_length, text) tuples
        
    Returns:
        Batched tensors
    """
    images, labels, label_lengths, texts = zip(*batch)
    
    # Stack images
    images = torch.stack(images, dim=0)
    
    # Pad labels to same length
    max_label_len = max(label_lengths)
    padded_labels = []
    for label in labels:
        padding = torch.zeros(max_label_len - len(label), dtype=torch.long)
        padded_label = torch.cat([label, padding])
        padded_labels.append(padded_label)
    
    padded_labels = torch.stack(padded_labels)
    label_lengths = torch.LongTensor(label_lengths)
    
    return images, padded_labels, label_lengths, texts


def train_epoch(model, dataloader, optimizer, criterion, device, converter):
    """
    Train for one epoch
    
    Args:
        model: CRNN model
        dataloader: Training dataloader
        optimizer: Optimizer
        criterion: CTC loss criterion
        device: Device (cuda/cpu)
        converter: Label converter
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0
    progress_bar = tqdm(dataloader, desc="Training")
    
    for images, labels, label_lengths, texts in progress_bar:
        images = images.to(device)
        labels = labels.to(device)
        label_lengths = label_lengths.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)  # (seq_len, batch, num_classes)
        
        # Prepare for CTC loss
        batch_size = images.size(0)
        seq_len = outputs.size(0)
        input_lengths = torch.full((batch_size,), seq_len, dtype=torch.long).to(device)
        
        # Flatten labels for CTC loss
        labels_flat = []
        for i in range(batch_size):
            labels_flat.extend(labels[i, :label_lengths[i]].tolist())
        labels_flat = torch.LongTensor(labels_flat).to(device)
        
        # Calculate loss
        loss = criterion(outputs, labels_flat, input_lengths, label_lengths)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device, converter):
    """
    Validate model
    
    Args:
        model: CRNN model
        dataloader: Validation dataloader
        criterion: CTC loss criterion
        device: Device
        converter: Label converter
        
    Returns:
        Average validation loss and character error rate
    """
    model.eval()
    total_loss = 0
    total_cer = 0
    num_samples = 0
    
    with torch.no_grad():
        for images, labels, label_lengths, texts in tqdm(dataloader, desc="Validating"):
            images = images.to(device)
            labels = labels.to(device)
            label_lengths = label_lengths.to(device)
            
            # Forward pass
            outputs = model(images)
            
            batch_size = images.size(0)
            seq_len = outputs.size(0)
            input_lengths = torch.full((batch_size,), seq_len, dtype=torch.long).to(device)
            
            # Flatten labels
            labels_flat = []
            for i in range(batch_size):
                labels_flat.extend(labels[i, :label_lengths[i]].tolist())
            labels_flat = torch.LongTensor(labels_flat).to(device)
            
            # Calculate loss
            loss = criterion(outputs, labels_flat, input_lengths, label_lengths)
            total_loss += loss.item()
            
            # Calculate CER (Character Error Rate)
            outputs = outputs.permute(1, 0, 2)  # (batch, seq_len, num_classes)
            _, preds = outputs.max(2)  # (batch, seq_len)
            
            for i in range(batch_size):
                pred_indices = preds[i].cpu().numpy()
                pred_text = converter.decode(pred_indices)
                gt_text = texts[i]
                
                # Calculate character-level edit distance
                cer = calculate_cer(pred_text, gt_text)
                total_cer += cer
                num_samples += 1
    
    avg_loss = total_loss / len(dataloader)
    avg_cer = total_cer / num_samples if num_samples > 0 else 0
    
    return avg_loss, avg_cer


def calculate_cer(pred: str, target: str) -> float:
    """
    Calculate Character Error Rate
    
    Args:
        pred: Predicted text
        target: Target text
        
    Returns:
        CER value
    """
    if len(target) == 0:
        return 1.0 if len(pred) > 0 else 0.0
    
    # Simple character-level edit distance
    distance = levenshtein_distance(pred, target)
    return distance / len(target)


def levenshtein_distance(s1: str, s2: str) -> int:
    """Calculate Levenshtein distance between two strings"""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]


def train_model(
    train_csv, val_csv, img_dir, output_dir,
    num_epochs=50, batch_size=32, learning_rate=0.001,
    device='cuda', save_interval=5
):
    """
    Main training function
    
    Args:
        train_csv: Path to training CSV
        val_csv: Path to validation CSV
        img_dir: Image directory
        output_dir: Output directory for checkpoints
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: Device to train on
        save_interval: Save checkpoint every N epochs
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Build character vocabulary
    print("Building character vocabulary...")
    df = pd.read_csv(train_csv)
    all_chars = set()
    for text in df['text']:
        all_chars.update(str(text))
    characters = ''.join(sorted(all_chars))
    print(f"Vocabulary size: {len(characters)} characters")
    
    # Save vocabulary
    vocab_path = os.path.join(output_dir, 'vocabulary.txt')
    with open(vocab_path, 'w', encoding='utf-8') as f:
        f.write(characters)
    
    # Initialize converter
    converter = CTCLabelConverter(characters)
    
    # Initialize preprocessor
    preprocessor = ImagePreprocessor(target_height=64, target_width=512)
    
    # Create datasets
    print("Loading datasets...")
    train_dataset = AlgorithmDataset(train_csv, img_dir, converter, preprocessor)
    val_dataset = AlgorithmDataset(val_csv, img_dir, converter, preprocessor)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=4, collate_fn=collate_fn, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn, pin_memory=True
    )
    
    # Create model
    print("Creating model...")
    model = create_model(num_classes=converter.num_classes, hidden_size=256, num_lstm_layers=2)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    # Training loop
    best_cer = float('inf')
    
    print("Starting training...")
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, converter)
        
        # Validate
        val_loss, val_cer = validate(model, val_loader, criterion, device, converter)
        
        # Update learning rate
        scheduler.step()
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val CER: {val_cer:.4f}")
        
        # Save best model
        if val_cer < best_cer:
            best_cer = val_cer
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_cer': val_cer,
                'vocabulary': characters,
            }, os.path.join(output_dir, 'best_model.pth'))
            print(f"Saved best model (CER: {val_cer:.4f})")
        
        # Regular checkpoint
        if (epoch + 1) % save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_cer': val_cer,
            }, os.path.join(output_dir, f'checkpoint_epoch_{epoch+1}.pth'))
    
    print("\nTraining completed!")
    print(f"Best validation CER: {best_cer:.4f}")


if __name__ == "__main__":
    # Configuration for Kaggle
    TRAIN_CSV = "/kaggle/input/your-dataset/train.csv"
    VAL_CSV = "/kaggle/input/your-dataset/val.csv"
    IMG_DIR = "/kaggle/input/your-dataset/images"
    OUTPUT_DIR = "/kaggle/working/checkpoints"
    
    # Train model
    train_model(
        train_csv=TRAIN_CSV,
        val_csv=VAL_CSV,
        img_dir=IMG_DIR,
        output_dir=OUTPUT_DIR,
        num_epochs=50,
        batch_size=32,
        learning_rate=0.001,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        save_interval=5
    )
