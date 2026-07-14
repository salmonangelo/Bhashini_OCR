import torch
import torch.nn as nn
import torch.nn.functional as F

class CRNN(nn.Module):
    def __init__(
        self, 
        vocab_size: int, 
        in_channels: int = 1, 
        hidden_size: int = 256, 
        dropout: float = 0.2
    ):
        """
        Convolutional Recurrent Neural Network (CRNN) for handwritten OCR.
        
        Args:
            vocab_size (int): Size of the character vocabulary (output classes).
            in_channels (int): Input image channel count (default: 1 for grayscale).
            hidden_size (int): Hidden size of the LSTM layers (default: 256).
            dropout (float): Dropout probability for LSTM layers (default: 0.2).
        """
        super(CRNN, self).__init__()
        
        # 1. CNN Feature Extractor
        # Reduces image height from 32 down to 1, while preserving temporal (width) resolution.
        self.cnn = nn.Sequential(
            # Stage 1: (B, in_channels, 32, W) -> (B, 64, 16, W/2)
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Stage 2: (B, 64, 16, W/2) -> (B, 128, 8, W/4)
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Stage 3: (B, 128, 8, W/4) -> (B, 256, 8, W/4)
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            
            # Stage 4: (B, 256, 8, W/4) -> (B, 256, 4, W/4 + 1)
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 1), padding=(0, 1)),
            
            # Stage 5: (B, 256, 4, W/4 + 1) -> (B, 512, 4, W/4 + 1)
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            
            # Stage 6: (B, 512, 4, W/4 + 1) -> (B, 512, 2, W/4 + 2)
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 1), padding=(0, 1)),
            
            # Stage 7: (B, 512, H', W') -> (B, 512, H'', W'')
            nn.Conv2d(512, 512, kernel_size=(2, 2), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            
            # Adaptive pool: collapse any remaining height to 1, regardless of input IMAGE_HEIGHT.
            # This makes the model height-agnostic (works for 32, 48, 64, etc.)
            nn.AdaptiveAvgPool2d((1, None))  # (B, 512, 1, W_seq)
        )
        
        # 2. Bidirectional LSTM layers
        # Input features to LSTM has size 512 (number of channels from Conv7)
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=dropout
        )
        
        # 3. Prediction Layer
        # Concatenates outputs of forward and backward LSTMs (hidden_size * 2)
        self.fc = nn.Linear(hidden_size * 2, vocab_size)
        
        # 4. Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        """Standard He (Kaiming) and normal weight initialization for stability and fast convergence."""
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LSTM):
            for name, param in m.named_parameters():
                if 'weight_ih' in name:
                    nn.init.orthogonal_(param.data)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param.data)
                elif 'bias' in name:
                    # Set forget gate bias to 1.0 (standard LSTM initialization trick)
                    param.data.fill_(0)
                    n = param.size(0)
                    param.data[n//4:n//2].fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        CRNN Forward pass.
        
        Args:
            x (torch.Tensor): Input image tensor of shape (B, in_channels, height, width).
                              Height is flexible (e.g. 32, 48, 64) — AdaptiveAvgPool
                              collapses it to 1 before the RNN stage.
                              
        Returns:
            torch.Tensor: Log probabilities of shape (W_seq, B, vocab_size).
        """
        # 1. Feature extraction using CNN
        features = self.cnn(x)  # Shape: (B, 512, 1, W_seq)
        
        # 2. Sequence conversion
        # Squeeze the height dimension (which is 1)
        features = features.squeeze(2)  # Shape: (B, 512, W_seq)
        
        # Permute dimensions to match PyTorch LSTM sequence-first input: (W_seq, B, Features)
        features = features.permute(2, 0, 1)  # Shape: (W_seq, B, 512)
        
        # 3. Recurrent processing
        rnn_out, _ = self.rnn(features)  # Shape: (W_seq, B, hidden_size * 2)
        
        # 4. Projection
        logits = self.fc(rnn_out)  # Shape: (W_seq, B, vocab_size)
        
        # 5. Log Softmax for PyTorch CTCLoss compatibility
        log_probs = F.log_softmax(logits, dim=2)
        
        return log_probs
