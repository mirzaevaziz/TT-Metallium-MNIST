import json
import os
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_loader import MNISTDataModule
from model import MLP, create_model


class Trainer:
    """
    Trainer class for MNIST MLP model.
    """

    def __init__(
        self,
        model,
        train_loader,
        test_loader,
        device="cpu",
        learning_rate=0.001,
        save_dir="./checkpoints",
    ):
        """
        Initialize the trainer.

        Args:
            model (nn.Module): The MLP model to train
            train_loader (DataLoader): Training data loader
            test_loader (DataLoader): Test data loader
            device (str): Device to train on ('cpu' or 'cuda')
            learning_rate (float): Learning rate for optimizer
            save_dir (str): Directory to save model checkpoints
        """
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.learning_rate = learning_rate
        self.save_dir = save_dir

        # Create save directory if it doesn't exist
        os.makedirs(save_dir, exist_ok=True)

        # Loss function and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        # Training history
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "test_loss": [],
            "test_acc": [],
        }

    def train_epoch(self, epoch):
        """
        Train for one epoch.

        Args:
            epoch (int): Current epoch number

        Returns:
            tuple: (average_loss, accuracy)
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for images, labels in pbar:
            # Move data to device
            images, labels = images.to(self.device), labels.to(self.device)

            # Zero the gradients
            self.optimizer.zero_grad()

            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # Backward pass and optimization
            loss.backward()
            self.optimizer.step()

            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Update progress bar
            pbar.set_postfix(
                {"loss": f"{loss.item():.4f}", "acc": f"{100 * correct / total:.2f}%"}
            )

        avg_loss = running_loss / len(self.train_loader)
        accuracy = 100 * correct / total

        return avg_loss, accuracy

    def evaluate(self):
        """
        Evaluate the model on the test set.

        Returns:
            tuple: (average_loss, accuracy)
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_loss = running_loss / len(self.test_loader)
        accuracy = 100 * correct / total

        return avg_loss, accuracy

    def train(self, num_epochs=10, save_best=True):
        """
        Train the model for multiple epochs.

        Args:
            num_epochs (int): Number of epochs to train
            save_best (bool): Whether to save the best model based on test accuracy
        """
        print("=" * 70)
        print("Starting Training")
        print("=" * 70)
        print(f"Device: {self.device}")
        print(f"Number of epochs: {num_epochs}")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Test samples: {len(self.test_loader.dataset)}")
        print("=" * 70)

        best_acc = 0.0

        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss, train_acc = self.train_epoch(epoch)

            # Evaluate
            test_loss, test_acc = self.evaluate()

            # Update history
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["test_loss"].append(test_loss)
            self.history["test_acc"].append(test_acc)

            # Print epoch summary
            print(f"\nEpoch {epoch}/{num_epochs}:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")

            # Save best model
            if save_best and test_acc > best_acc:
                best_acc = test_acc
                self.save_checkpoint("best_model.pth", epoch, test_acc)
                print(f"  ✓ New best model saved! (Accuracy: {best_acc:.2f}%)")

            print("-" * 70)

        # Save final model
        self.save_checkpoint("final_model.pth", num_epochs, test_acc)

        # Save training history
        self.save_history()

        print("\n" + "=" * 70)
        print("Training Complete!")
        print(f"Best Test Accuracy: {best_acc:.2f}%")
        print("=" * 70)

    def save_checkpoint(self, filename, epoch, accuracy):
        """
        Save model checkpoint.

        Args:
            filename (str): Name of the checkpoint file
            epoch (int): Current epoch number
            accuracy (float): Current accuracy
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "accuracy": accuracy,
            "history": self.history,
            "model_config": {
                "input_size": self.model.input_size,
                "hidden_sizes": self.model.hidden_sizes,
                "num_classes": self.model.num_classes,
            },
        }

        filepath = os.path.join(self.save_dir, filename)
        torch.save(checkpoint, filepath)

    def save_history(self):
        """
        Save training history to JSON file.
        """
        history_file = os.path.join(self.save_dir, "training_history.json")
        with open(history_file, "w") as f:
            json.dump(self.history, f, indent=4)
        print(f"Training history saved to {history_file}")

    @staticmethod
    def load_checkpoint(filepath, model, optimizer=None):
        """
        Load model from checkpoint.

        Args:
            filepath (str): Path to checkpoint file
            model (nn.Module): Model to load weights into
            optimizer (optim.Optimizer, optional): Optimizer to load state into

        Returns:
            dict: Checkpoint information
        """
        checkpoint = torch.load(filepath, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        return checkpoint


def main():
    """
    Main training function.
    """
    # Configuration
    config = {
        "batch_size": 64,
        "learning_rate": 0.001,
        "num_epochs": 10,
        "hidden_sizes": [512, 256, 128],
        "save_dir": "./checkpoints",
    }

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # Load data
    print("Loading MNIST dataset...")
    data_module = MNISTDataModule(batch_size=config["batch_size"], normalize=True)
    data_module.setup()
    print()

    # Create model
    print("Creating MLP model...")
    model = create_model(
        input_size=784,
        hidden_sizes=config["hidden_sizes"],
        num_classes=10,
        device=device,
    )
    model.print_architecture()
    print()

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=data_module.train_loader,
        test_loader=data_module.test_loader,
        device=device,
        learning_rate=config["learning_rate"],
        save_dir=config["save_dir"],
    )

    # Train model
    trainer.train(num_epochs=config["num_epochs"], save_best=True)

    # Save configuration
    config_file = os.path.join(config["save_dir"], "config.json")
    with open(config_file, "w") as f:
        json.dump(config, f, indent=4)
    print(f"\nConfiguration saved to {config_file}")


if __name__ == "__main__":
    main()
