"""
Visualization utilities for MNIST MLP project.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_training_history(
    history_file="./checkpoints/training_history.json", save_path=None
):
    """
    Plot training history (loss and accuracy curves).

    Args:
        history_file (str): Path to training history JSON file
        save_path (str, optional): Path to save the plot
    """
    if not os.path.exists(history_file):
        print(f"History file not found: {history_file}")
        return

    with open(history_file, "r") as f:
        history = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Plot loss
    ax1.plot(epochs, history["train_loss"], "b-", label="Training Loss", linewidth=2)
    ax1.plot(epochs, history["test_loss"], "r-", label="Test Loss", linewidth=2)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.set_title("Training and Test Loss", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Plot accuracy
    ax2.plot(epochs, history["train_acc"], "b-", label="Training Accuracy", linewidth=2)
    ax2.plot(epochs, history["test_acc"], "r-", label="Test Accuracy", linewidth=2)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.set_title("Training and Test Accuracy", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    else:
        plt.show()


def visualize_model_predictions(
    model, data_loader, device="cpu", num_samples=10, save_path=None
):
    """
    Visualize model predictions on sample images.

    Args:
        model: Trained model
        data_loader: DataLoader with test samples
        device (str): Device to run on
        num_samples (int): Number of samples to visualize
        save_path (str, optional): Path to save the plot
    """
    model.eval()

    # Get a batch of samples
    images, labels = next(iter(data_loader))
    images, labels = images.to(device), labels.to(device)

    # Get predictions
    with torch.no_grad():
        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)
        predictions = torch.argmax(outputs, dim=1)

    # Plot
    num_samples = min(num_samples, len(images))
    cols = 5
    rows = (num_samples + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    axes = axes.ravel() if num_samples > 1 else [axes]

    for i in range(num_samples):
        img = images[i].cpu().squeeze()
        label = labels[i].cpu().item()
        pred = predictions[i].cpu().item()
        prob = probabilities[i][pred].cpu().item()

        axes[i].imshow(img, cmap="gray")

        # Color: green if correct, red if wrong
        color = "green" if pred == label else "red"
        axes[i].set_title(
            f"True: {label} | Pred: {pred}\nConf: {prob:.2%}",
            color=color,
            fontweight="bold",
        )
        axes[i].axis("off")

    # Hide unused subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Predictions saved to {save_path}")
    else:
        plt.show()


def visualize_weights(model, layer_idx=0, save_path=None):
    """
    Visualize weights of a specific layer.

    Args:
        model: The model
        layer_idx (int): Index of the layer to visualize (0-indexed)
        save_path (str, optional): Path to save the plot
    """
    # Get the weights from the specified layer
    layer_name = f"network.{layer_idx * 3}"  # Each layer has Linear, ReLU, Dropout
    layer = dict(model.named_modules())[layer_name]

    if not hasattr(layer, "weight"):
        print(f"Layer {layer_name} does not have weights")
        return

    weights = layer.weight.data.cpu().numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Plot weight distribution
    ax1.hist(weights.flatten(), bins=50, edgecolor="black", alpha=0.7)
    ax1.set_xlabel("Weight Value", fontsize=12)
    ax1.set_ylabel("Frequency", fontsize=12)
    ax1.set_title(
        f"Weight Distribution - Layer {layer_idx}", fontsize=14, fontweight="bold"
    )
    ax1.grid(True, alpha=0.3)

    # Plot weight heatmap (sample)
    num_neurons = min(50, weights.shape[0])
    num_inputs = min(100, weights.shape[1])
    weight_sample = weights[:num_neurons, :num_inputs]

    im = ax2.imshow(weight_sample, cmap="coolwarm", aspect="auto")
    ax2.set_xlabel("Input Dimension", fontsize=12)
    ax2.set_ylabel("Neuron Index", fontsize=12)
    ax2.set_title(
        f"Weight Heatmap - Layer {layer_idx} (Sample)", fontsize=14, fontweight="bold"
    )
    plt.colorbar(im, ax=ax2)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Weight visualization saved to {save_path}")
    else:
        plt.show()


def plot_confusion_matrix(model, data_loader, device="cpu", save_path=None):
    """
    Plot confusion matrix for model predictions.

    Args:
        model: Trained model
        data_loader: DataLoader with test samples
        device (str): Device to run on
        save_path (str, optional): Path to save the plot
    """
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    # Compute confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    # Plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar_kws={"label": "Count"})
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()


def main():
    """
    Main visualization function.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Visualize MNIST MLP Results")
    parser.add_argument("--history", action="store_true", help="Plot training history")
    parser.add_argument(
        "--predictions", action="store_true", help="Visualize model predictions"
    )
    parser.add_argument(
        "--weights", action="store_true", help="Visualize model weights"
    )
    parser.add_argument(
        "--confusion", action="store_true", help="Plot confusion matrix"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="./checkpoints/best_model.pth",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--all", action="store_true", help="Generate all visualizations"
    )

    args = parser.parse_args()

    if args.history or args.all:
        print("Plotting training history...")
        plot_training_history(save_path="training_history.png")

    if args.predictions or args.weights or args.confusion or args.all:
        # Load model and data
        from data_loader import MNISTDataModule
        from model import create_model

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("Loading model and data...")
        checkpoint = torch.load(args.model, map_location=device)
        model_config = checkpoint.get(
            "model_config",
            {"input_size": 784, "hidden_sizes": [512, 256, 128], "num_classes": 10},
        )

        model = create_model(
            input_size=model_config["input_size"],
            hidden_sizes=model_config["hidden_sizes"],
            num_classes=model_config["num_classes"],
            device=device,
        )
        model.load_state_dict(checkpoint["model_state_dict"])

        data_module = MNISTDataModule(batch_size=64)
        data_module.setup()

        if args.predictions or args.all:
            print("Visualizing predictions...")
            visualize_model_predictions(
                model,
                data_module.test_loader,
                device,
                num_samples=10,
                save_path="predictions.png",
            )

        if args.weights or args.all:
            print("Visualizing weights...")
            visualize_weights(model, layer_idx=0, save_path="weights.png")

        if args.confusion or args.all:
            print("Plotting confusion matrix...")
            try:
                plot_confusion_matrix(
                    model,
                    data_module.test_loader,
                    device,
                    save_path="confusion_matrix.png",
                )
            except ImportError:
                print("Note: Install scikit-learn and seaborn for confusion matrix:")
                print("  pip install scikit-learn seaborn")


if __name__ == "__main__":
    main()
