"""
OCR Model Architecture: CNN-RNN-CTC for Handwritten Algorithm Recognition
Implements CRNN (Convolutional Recurrent Neural Network) with CTC Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNEncoder(nn.Module):
    """CNN Encoder for feature extraction from images"""
    
    def __init__(self, input_channels: int = 1):
        """
        Initialize CNN encoder
        
        Args:
            input_channels: Number of input channels (1 for grayscale)
        """
        super(CNNEncoder, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 64x32x256
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 128x16x128
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        
        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))  # 256x8x128
        
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(512)
        
        self.conv6 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(512)
        self.pool4 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))  # 512x4x128
        
        self.conv7 = nn.Conv2d(512, 512, kernel_size=2, padding=0)
        self.bn7 = nn.BatchNorm2d(512)  # 512x3x127
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (batch, 1, 64, 512)
            
        Returns:
            Feature maps (batch, channels, height, width)
        """
        # Layer 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        
        # Layer 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        
        # Layer 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        
        # Layer 4
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.pool3(x)
        
        # Layer 5
        x = self.conv5(x)
        x = self.bn5(x)
        x = F.relu(x)
        
        # Layer 6
        x = self.conv6(x)
        x = self.bn6(x)
        x = F.relu(x)
        x = self.pool4(x)
        
        # Layer 7
        x = self.conv7(x)
        x = self.bn7(x)
        x = F.relu(x)
        
        return x


class BidirectionalLSTM(nn.Module):
    """Bidirectional LSTM for sequence modeling"""
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        Initialize Bidirectional LSTM
        
        Args:
            input_size: Input feature size
            hidden_size: LSTM hidden size
            output_size: Output feature size
        """
        super(BidirectionalLSTM, self).__init__()
        
        self.lstm = nn.LSTM(input_size, hidden_size, bidirectional=True, batch_first=True)
        self.linear = nn.Linear(hidden_size * 2, output_size)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (batch, seq_len, input_size)
            
        Returns:
            Output tensor (batch, seq_len, output_size)
        """
        recurrent, _ = self.lstm(x)
        output = self.linear(recurrent)
        return output


class CRNN(nn.Module):
    """
    Complete CRNN model for OCR
    Combines CNN encoder with RNN decoder and CTC loss
    """
    
    def __init__(self, num_classes: int, hidden_size: int = 256, num_lstm_layers: int = 2):
        """
        Initialize CRNN model
        
        Args:
            num_classes: Number of output classes (characters + blank)
            hidden_size: LSTM hidden size
            num_lstm_layers: Number of LSTM layers
        """
        super(CRNN, self).__init__()
        
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        
        # CNN encoder
        self.encoder = CNNEncoder(input_channels=1)
        
        # RNN decoder
        self.lstm_layers = nn.ModuleList()
        
        # First LSTM layer
        self.lstm_layers.append(
            BidirectionalLSTM(512 * 3, hidden_size, hidden_size)
        )
        
        # Additional LSTM layers
        for _ in range(num_lstm_layers - 1):
            self.lstm_layers.append(
                BidirectionalLSTM(hidden_size, hidden_size, hidden_size)
            )
        
        # Output layer
        self.output_layer = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input images (batch, 1, height, width)
            
        Returns:
            Log probabilities (seq_len, batch, num_classes)
        """
        # CNN encoding
        conv_output = self.encoder(x)  # (batch, 512, 3, 127)
        
        batch, channels, height, width = conv_output.size()
        
        # Reshape for RNN: (batch, width, channels * height)
        conv_output = conv_output.permute(0, 3, 1, 2)  # (batch, width, channels, height)
        conv_output = conv_output.reshape(batch, width, channels * height)
        
        # RNN processing
        rnn_output = conv_output
        for lstm_layer in self.lstm_layers:
            rnn_output = lstm_layer(rnn_output)
        
        # Output projection
        output = self.output_layer(rnn_output)  # (batch, seq_len, num_classes)
        
        # Permute for CTC loss: (seq_len, batch, num_classes)
        output = output.permute(1, 0, 2)
        
        # Apply log softmax
        output = F.log_softmax(output, dim=2)
        
        return output


class CTCLabelConverter:
    """
    Converts between text and integer labels for CTC loss
    """
    
    def __init__(self, characters: str):
        """
        Initialize converter
        
        Args:
            characters: String of all possible characters
        """
        # Add blank token at index 0
        self.characters = '-' + characters  # '-' is blank token
        self.char_to_idx = {char: idx for idx, char in enumerate(self.characters)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.num_classes = len(self.characters)
    
    def encode(self, text: str) -> list:
        """
        Encode text to integer labels
        
        Args:
            text: Input text
            
        Returns:
            List of integer labels
        """
        return [self.char_to_idx.get(char, 0) for char in text]
    
    def decode(self, indices: list) -> str:
        """
        Decode integer labels to text (removing blanks and duplicates)
        
        Args:
            indices: List of integer labels
            
        Returns:
            Decoded text
        """
        chars = []
        prev_idx = None
        
        for idx in indices:
            # Skip blank token
            if idx == 0:
                prev_idx = None
                continue
            
            # Skip repeated characters
            if idx == prev_idx:
                continue
            
            chars.append(self.idx_to_char.get(idx, ''))
            prev_idx = idx
        
        return ''.join(chars)


def create_model(num_classes: int, hidden_size: int = 256, num_lstm_layers: int = 2):
    """
    Factory function to create CRNN model
    
    Args:
        num_classes: Number of character classes
        hidden_size: LSTM hidden size
        num_lstm_layers: Number of LSTM layers
        
    Returns:
        CRNN model
    """
    model = CRNN(num_classes=num_classes, hidden_size=hidden_size, num_lstm_layers=num_lstm_layers)
    return model


if __name__ == "__main__":
    # Test model
    batch_size = 4
    height = 64
    width = 512
    num_classes = 100  # Example: 100 different characters
    
    # Create model
    model = create_model(num_classes=num_classes, hidden_size=256, num_lstm_layers=2)
    
    # Create random input
    x = torch.randn(batch_size, 1, height, width)
    
    # Forward pass
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")  # (seq_len, batch, num_classes)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
