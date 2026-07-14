import os
import sys
import torch

# Add root folder to sys.path to run from handwriting_ocr directory
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from handwriting_ocr.model import CRNN

def count_parameters(model: torch.nn.Module) -> tuple:
    """Count total and trainable parameters of a PyTorch model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def main():
    print("=" * 60)
    print("                CRNN MODEL SUMMARY")
    print("=" * 60)
    
    # Instantiate the model with representative vocab size (e.g. 353)
    vocab_size = 353
    in_channels = 1
    hidden_size = 256
    dropout = 0.2
    
    model = CRNN(
        vocab_size=vocab_size, 
        in_channels=in_channels, 
        hidden_size=hidden_size, 
        dropout=dropout
    )
    
    # 1. Print Model Architecture (PyTorch structure)
    print("Model Architecture:")
    print(model)
    print("-" * 60)
    
    # 2. Count parameters
    total_params, trainable_params = count_parameters(model)
    print(f"Total Parameters:      {total_params:,}")
    print(f"Trainable Parameters:  {trainable_params:,}")
    print(f"Non-trainable Params:  {total_params - trainable_params:,}")
    print("-" * 60)
    
    # 3. Shape validation with dummy tensor
    # Typical batch: batch_size=32, height=32, width=512 (maximum width)
    batch_size = 32
    height = 32
    width = 512
    
    input_tensor = torch.randn(batch_size, in_channels, height, width)
    print(f"Input Tensor Shape:    {input_tensor.shape}")
    
    # Run forward pass (disable grads)
    model.eval()
    with torch.no_grad():
        # Trace CNN outputs
        cnn_out = model.cnn(input_tensor)
        print(f"CNN Feature Map Shape: {cnn_out.shape} -> (B, Channels, Height, Width)")
        
        # Squeeze height
        squeezed = cnn_out.squeeze(2)
        print(f"After Squeeze H:       {squeezed.shape} -> (B, Channels, Sequence_Length)")
        
        # Permute
        permuted = squeezed.permute(2, 0, 1)
        print(f"After Permute:         {permuted.shape} -> (Sequence_Length, B, Features)")
        
        # RNN outputs
        rnn_out, _ = model.rnn(permuted)
        print(f"LSTM Output Shape:     {rnn_out.shape} -> (Sequence_Length, B, 2 * Hidden_Size)")
        
        # Final logits
        output_tensor = model(input_tensor)
        print(f"Final Logits Shape:    {output_tensor.shape} -> (Sequence_Length, B, Vocab_Size)")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
