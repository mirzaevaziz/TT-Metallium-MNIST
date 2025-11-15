#!/usr/bin/env python3
"""
Quick start script to demonstrate MNIST MLP functionality.
This script shows basic usage without training the full model.
"""

import numpy as np
import torch

from data_loader import MNISTDataModule, MNISTPreprocessor
from model import create_model


def main():
    print("=" * 80)
    print("MNIST MLP - Quick Start Demo")
    print("=" * 80)

    # 1. Create Model
    print("\n1. Creating MLP Model...")
    print("-" * 80)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(device=device)
    model.print_architecture()

    # 2. Load MNIST Dataset
    print("\n2. Loading MNIST Dataset...")
    print("-" * 80)
    data_module = MNISTDataModule(batch_size=32, normalize=True)
    data_module.setup()

    # 3. Get Sample Batch
    print("\n3. Processing Sample Batch...")
    print("-" * 80)
    images, labels = data_module.get_sample_batch("train")
    print(f"Batch shape: {images.shape}")
    print(f"Labels: {labels[:10].tolist()}")

    # 4. Test Forward Pass
    print("\n4. Testing Forward Pass...")
    print("-" * 80)
    model.eval()
    with torch.no_grad():
        outputs = model(images.to(device))
        predictions = torch.argmax(outputs, dim=1)

    print(f"Output shape: {outputs.shape}")
    print(f"Predictions (first 10): {predictions[:10].cpu().tolist()}")
    print(f"Actual labels (first 10): {labels[:10].tolist()}")

    # 5. Test Preprocessor
    print("\n5. Testing Preprocessor...")
    print("-" * 80)
    preprocessor = MNISTPreprocessor(flatten=True, normalize=True)

    # Get single image
    single_img, single_label = data_module.train_dataset[0]
    print(f"Original image shape: {single_img.shape}")
    print(f"Label: {single_label}")

    # Flatten
    flattened = single_img.view(-1)
    print(f"Flattened shape: {flattened.shape}")
    print(f"Value range: [{flattened.min():.3f}, {flattened.max():.3f}]")

    # 6. Layer Dimensions
    print("\n6. Layer Dimensions Analysis...")
    print("-" * 80)
    dimensions = model.get_layer_dimensions()
    for layer_name, input_dim, output_dim in dimensions:
        print(f"  {layer_name}: {input_dim} → {output_dim}")

    # 7. Summary
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    print(f"✓ Model created with {model.count_parameters():,} parameters")
    print(f"✓ Dataset loaded: {len(data_module.train_dataset):,} training samples")
    print(f"✓ Dataset loaded: {len(data_module.test_dataset):,} test samples")
    print(f"✓ Device: {device}")
    print(f"✓ Batch size: 32")
    print("\nNext Steps:")
    print("  1. Run 'python train.py' to train the model")
    print("  2. Run 'python analyze.py --all' for detailed analysis")
    print("  3. After training, use 'python inference.py' for predictions")
    print("=" * 80)


if __name__ == "__main__":
    main()
