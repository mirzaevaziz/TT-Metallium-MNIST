import json
import os

import torch

from model import create_model


def analyze_model_architecture(model_path=None):
    """
    Analyze and display detailed model architecture information.

    Args:
        model_path (str, optional): Path to a trained model checkpoint
    """
    print("=" * 80)
    print("MNIST MLP Architecture Analysis")
    print("=" * 80)

    # Create a fresh model or load from checkpoint
    if model_path and os.path.exists(model_path):
        print(f"\nLoading model from: {model_path}")
        checkpoint = torch.load(model_path, map_location="cpu")
        model_config = checkpoint.get(
            "model_config",
            {"input_size": 784, "hidden_sizes": [512, 256, 128], "num_classes": 10},
        )
        model = create_model(
            input_size=model_config["input_size"],
            hidden_sizes=model_config["hidden_sizes"],
            num_classes=model_config["num_classes"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])

        print(f"Model trained for {checkpoint.get('epoch', 'N/A')} epochs")
        print(f"Best accuracy: {checkpoint.get('accuracy', 'N/A'):.2f}%")
    else:
        print("\nCreating default model architecture...")
        model = create_model()

    print("\n" + "=" * 80)

    # Print basic architecture
    model.print_architecture()

    # Detailed layer analysis
    print("\n" + "=" * 80)
    print("Detailed Layer Analysis")
    print("=" * 80)

    total_params = 0
    print(f"\n{'Layer Name':<30} {'Type':<20} {'Parameters':<15}")
    print("-" * 80)

    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Leaf modules only
            num_params = sum(p.numel() for p in module.parameters())
            if num_params > 0:
                total_params += num_params
                layer_type = module.__class__.__name__
                print(f"{name:<30} {layer_type:<20} {num_params:>15,}")

    print("-" * 80)
    print(f"{'Total Trainable Parameters':<50} {total_params:>15,}")
    print("=" * 80)

    # Weight statistics
    print("\n" + "=" * 80)
    print("Weight Statistics")
    print("=" * 80)

    for name, param in model.named_parameters():
        if "weight" in name:
            print(f"\n{name}:")
            print(f"  Shape: {tuple(param.shape)}")
            print(f"  Mean: {param.mean().item():.6f}")
            print(f"  Std: {param.std().item():.6f}")
            print(f"  Min: {param.min().item():.6f}")
            print(f"  Max: {param.max().item():.6f}")

    return model


def analyze_layer_dimensions():
    """
    Analyze and visualize layer dimensions and data flow.
    """
    print("=" * 80)
    print("Layer Dimensions and Data Flow Analysis")
    print("=" * 80)

    # Default configuration
    input_size = 784
    hidden_sizes = [512, 256, 128]
    num_classes = 10

    print(f"\nInput Configuration:")
    print(f"  Image size: 28x28 pixels")
    print(f"  Flattened input: {input_size} features")
    print(f"  Number of classes: {num_classes}")

    print(f"\n" + "=" * 80)
    print("Data Flow Through Network")
    print("=" * 80)

    current_size = input_size
    print(f"\nInput Layer: [{current_size}]")
    print("  ↓")

    for i, hidden_size in enumerate(hidden_sizes):
        weight_params = current_size * hidden_size
        bias_params = hidden_size
        total_params = weight_params + bias_params

        print(f"\nHidden Layer {i+1}:")
        print(f"  Linear: [{current_size}] → [{hidden_size}]")
        print(
            f"  Parameters: {total_params:,} (weights: {weight_params:,}, bias: {bias_params:,})"
        )
        print(f"  Activation: ReLU")
        print(f"  Dropout: 0.2")
        print(f"  Output shape: [{hidden_size}]")
        print("  ↓")

        current_size = hidden_size

    # Output layer
    weight_params = current_size * num_classes
    bias_params = num_classes
    total_params = weight_params + bias_params

    print(f"\nOutput Layer:")
    print(f"  Linear: [{current_size}] → [{num_classes}]")
    print(
        f"  Parameters: {total_params:,} (weights: {weight_params:,}, bias: {bias_params:,})"
    )
    print(f"  Output shape: [{num_classes}]")

    print("\n" + "=" * 80)

    # Calculate total parameters
    total = 0
    current_size = input_size
    for hidden_size in hidden_sizes:
        total += (current_size * hidden_size) + hidden_size
        current_size = hidden_size
    total += (current_size * num_classes) + num_classes

    print(f"\nTotal Parameters: {total:,}")
    print("=" * 80)


def test_forward_pass():
    """
    Test forward pass with different input shapes.
    """
    print("=" * 80)
    print("Forward Pass Testing")
    print("=" * 80)

    model = create_model()
    model.eval()

    test_cases = [
        (
            "Single image (batch_size=1, channels=1, height=28, width=28)",
            (1, 1, 28, 28),
        ),
        ("Batch of 32 images", (32, 1, 28, 28)),
        ("Batch of 64 images", (64, 1, 28, 28)),
        ("Flattened single image", (1, 784)),
        ("Flattened batch", (32, 784)),
    ]

    for description, shape in test_cases:
        print(f"\nTest: {description}")
        print(f"  Input shape: {shape}")

        # Create dummy input
        dummy_input = torch.randn(shape)

        # Forward pass
        with torch.no_grad():
            output = model(dummy_input)

        print(f"  Output shape: {tuple(output.shape)}")
        print(f"  Output range: [{output.min().item():.3f}, {output.max().item():.3f}]")

        # Apply softmax to get probabilities
        probabilities = torch.softmax(output, dim=1)
        print(f"  Probability sum: {probabilities.sum(dim=1)[0].item():.6f}")
        print(f"  Predicted class (first sample): {output[0].argmax().item()}")

    print("\n" + "=" * 80)


def compare_architectures():
    """
    Compare different architecture configurations.
    """
    print("=" * 80)
    print("Architecture Comparison")
    print("=" * 80)

    architectures = [
        ("Small", [256, 128]),
        ("Medium (Default)", [512, 256, 128]),
        ("Large", [1024, 512, 256, 128]),
        ("Deep", [512, 512, 256, 256, 128]),
    ]

    print(f"\n{'Architecture':<25} {'Hidden Layers':<30} {'Parameters':<15}")
    print("-" * 80)

    for name, hidden_sizes in architectures:
        model = create_model(hidden_sizes=hidden_sizes)
        params = model.count_parameters()
        layers_str = str(hidden_sizes)
        print(f"{name:<25} {layers_str:<30} {params:>15,}")

    print("=" * 80)


def main():
    """
    Main analysis function.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Analyze MNIST MLP Architecture")
    parser.add_argument(
        "--model", type=str, default=None, help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--dimensions", action="store_true", help="Analyze layer dimensions"
    )
    parser.add_argument("--test", action="store_true", help="Test forward pass")
    parser.add_argument(
        "--compare", action="store_true", help="Compare different architectures"
    )
    parser.add_argument("--all", action="store_true", help="Run all analyses")

    args = parser.parse_args()

    # If no specific analysis is requested, show model architecture
    if not (args.dimensions or args.test or args.compare or args.all):
        analyze_model_architecture(args.model)
    else:
        if args.all or args.dimensions:
            analyze_layer_dimensions()
            print("\n")

        if args.all or args.test:
            test_forward_pass()
            print("\n")

        if args.all or args.compare:
            compare_architectures()
            print("\n")

        if args.model:
            print("\n")
            analyze_model_architecture(args.model)


if __name__ == "__main__":
    main()
