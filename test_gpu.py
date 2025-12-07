#!/usr/bin/env python3
"""
Quick test to verify GPU is working with PyTorch
"""

import torch
import torch.nn as nn

print("="*60)
print("GPU TEST")
print("="*60)

# Check CUDA availability
print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Version: {torch.version.cuda}")
print(f"Device Count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
    print(f"Current Device: {torch.cuda.current_device()}")
    
    # Get GPU memory info
    print(f"\nGPU Memory:")
    print(f"  Total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"  Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
    print(f"  Cached: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
    
    # Test with a simple tensor operation
    print("\nTesting GPU with tensor operations...")
    device = torch.device('cuda')
    
    # Create tensors on GPU
    x = torch.randn(1000, 1000, device=device)
    y = torch.randn(1000, 1000, device=device)
    
    # Perform operation
    z = torch.matmul(x, y)
    
    print(f"✓ Successfully created and multiplied 1000x1000 tensors on GPU")
    print(f"  Result shape: {z.shape}")
    print(f"  Result device: {z.device}")
    
    # Test with a simple model
    print("\nTesting GPU with a simple neural network...")
    model = nn.Sequential(
        nn.Linear(100, 50),
        nn.ReLU(),
        nn.Linear(50, 10)
    ).to(device)
    
    input_tensor = torch.randn(32, 100, device=device)
    output = model(input_tensor)
    
    print(f"✓ Successfully ran forward pass on GPU")
    print(f"  Input shape: {input_tensor.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Model device: {next(model.parameters()).device}")
    
    print(f"\nGPU Memory after operations:")
    print(f"  Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
    print(f"  Cached: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
    
    print("\n" + "="*60)
    print("✓ GPU IS WORKING CORRECTLY!")
    print("="*60)
else:
    print("\n❌ CUDA is not available. Training will use CPU.")
    print("="*60)
