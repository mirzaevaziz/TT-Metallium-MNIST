import argparse
import os

import numpy as np
import torch
from PIL import Image

from data_loader import MNISTPreprocessor
from model import MLP, create_model


class MNISTInference:
    """
    Inference pipeline for MNIST digit classification.
    """

    def __init__(self, model_path, device="cpu"):
        """
        Initialize the inference pipeline.

        Args:
            model_path (str): Path to the trained model checkpoint
            device (str): Device to run inference on ('cpu' or 'cuda')
        """
        self.device = device
        self.preprocessor = MNISTPreprocessor(flatten=False, normalize=True)

        # Load model
        self.model = self.load_model(model_path)
        self.model.eval()

    def load_model(self, model_path):
        """
        Load the trained model from checkpoint.

        Args:
            model_path (str): Path to the model checkpoint

        Returns:
            MLP: Loaded model
        """
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)

        # Get model configuration
        model_config = checkpoint.get(
            "model_config",
            {"input_size": 784, "hidden_sizes": [512, 256, 128], "num_classes": 10},
        )

        # Create model
        model = create_model(
            input_size=model_config["input_size"],
            hidden_sizes=model_config["hidden_sizes"],
            num_classes=model_config["num_classes"],
            device=self.device,
        )

        # Load weights
        model.load_state_dict(checkpoint["model_state_dict"])

        print(f"Model loaded successfully!")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  Accuracy: {checkpoint.get('accuracy', 'N/A'):.2f}%")

        return model

    def preprocess_image(self, image_input):
        """
        Preprocess input image for inference.

        Args:
            image_input: Can be PIL Image, numpy array, or file path

        Returns:
            torch.Tensor: Preprocessed image tensor
        """
        # Load image if it's a file path
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file not found: {image_input}")
            image = Image.open(image_input).convert("L")  # Convert to grayscale
        elif isinstance(image_input, np.ndarray):
            image = image_input
        else:
            image = image_input

        # Resize to 28x28 if needed
        if isinstance(image, Image.Image):
            if image.size != (28, 28):
                image = image.resize((28, 28), Image.Resampling.LANCZOS)
        elif isinstance(image, np.ndarray):
            if image.shape != (28, 28):
                image = Image.fromarray(image).resize(
                    (28, 28), Image.Resampling.LANCZOS
                )
                image = np.array(image)

        # Preprocess
        tensor = self.preprocessor.preprocess_single(image)

        return tensor

    def predict_single(self, image_input, return_probabilities=False):
        """
        Predict digit for a single image.

        Args:
            image_input: Can be PIL Image, numpy array, or file path
            return_probabilities (bool): Whether to return class probabilities

        Returns:
            int or tuple: Predicted digit (and probabilities if requested)
        """
        # Preprocess image
        tensor = self.preprocess_image(image_input)

        # Add batch dimension
        tensor = tensor.unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            output = self.model(tensor)
            probabilities = torch.softmax(output, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()

        if return_probabilities:
            probs = probabilities.squeeze().cpu().numpy()
            return predicted_class, probs

        return predicted_class

    def predict_batch(self, image_inputs, return_probabilities=False):
        """
        Predict digits for a batch of images.

        Args:
            image_inputs (list): List of images (PIL, numpy, or file paths)
            return_probabilities (bool): Whether to return class probabilities

        Returns:
            list or tuple: List of predicted digits (and probabilities if requested)
        """
        # Preprocess all images
        tensors = [self.preprocess_image(img) for img in image_inputs]
        batch = torch.stack(tensors).to(self.device)

        # Inference
        with torch.no_grad():
            outputs = self.model(batch)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_classes = torch.argmax(probabilities, dim=1).cpu().numpy()

        if return_probabilities:
            probs = probabilities.cpu().numpy()
            return predicted_classes.tolist(), probs

        return predicted_classes.tolist()

    def predict_with_confidence(self, image_input):
        """
        Predict digit with confidence score.

        Args:
            image_input: Can be PIL Image, numpy array, or file path

        Returns:
            tuple: (predicted_digit, confidence, all_probabilities)
        """
        predicted_digit, probabilities = self.predict_single(
            image_input, return_probabilities=True
        )
        confidence = probabilities[predicted_digit]

        return predicted_digit, confidence, probabilities

    def visualize_prediction(self, image_input, save_path=None):
        """
        Visualize prediction with probabilities.

        Args:
            image_input: Can be PIL Image, numpy array, or file path
            save_path (str, optional): Path to save the visualization
        """
        import matplotlib.pyplot as plt

        # Get prediction
        predicted_digit, confidence, probabilities = self.predict_with_confidence(
            image_input
        )

        # Load and preprocess image for display
        if isinstance(image_input, str):
            image = Image.open(image_input).convert("L")
        elif isinstance(image_input, np.ndarray):
            image = Image.fromarray(image_input)
        else:
            image = image_input

        if image.size != (28, 28):
            image = image.resize((28, 28), Image.Resampling.LANCZOS)

        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Plot image
        ax1.imshow(image, cmap="gray")
        ax1.set_title(f"Predicted: {predicted_digit} (Confidence: {confidence:.2%})")
        ax1.axis("off")

        # Plot probabilities
        ax2.bar(range(10), probabilities)
        ax2.set_xlabel("Digit")
        ax2.set_ylabel("Probability")
        ax2.set_title("Class Probabilities")
        ax2.set_xticks(range(10))
        ax2.set_ylim([0, 1])

        # Highlight predicted class
        ax2.bar(predicted_digit, probabilities[predicted_digit], color="red", alpha=0.7)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            print(f"Visualization saved to {save_path}")
        else:
            plt.show()


def main():
    """
    Main inference function with command-line interface.
    """
    parser = argparse.ArgumentParser(description="MNIST Digit Classification Inference")
    parser.add_argument(
        "--model",
        type=str,
        default="./checkpoints/best_model.pth",
        help="Path to the trained model checkpoint",
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input image or directory of images",
    )
    parser.add_argument(
        "--visualize", action="store_true", help="Visualize the prediction"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Path to save visualization"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run inference on",
    )

    args = parser.parse_args()

    # Initialize inference pipeline
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    inference = MNISTInference(args.model, device=device)

    # Check if input is a directory or single image
    if os.path.isdir(args.image):
        # Process all images in directory
        image_files = [
            os.path.join(args.image, f)
            for f in os.listdir(args.image)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        ]

        if not image_files:
            print(f"No image files found in {args.image}")
            return

        print(f"Processing {len(image_files)} images...")
        predictions = inference.predict_batch(image_files)

        for img_path, pred in zip(image_files, predictions):
            print(f"{os.path.basename(img_path)}: {pred}")

    else:
        # Process single image
        if args.visualize:
            inference.visualize_prediction(args.image, save_path=args.output)
        else:
            predicted_digit, confidence, probabilities = (
                inference.predict_with_confidence(args.image)
            )
            print(f"\nPrediction Results:")
            print(f"  Predicted Digit: {predicted_digit}")
            print(f"  Confidence: {confidence:.2%}")
            print(f"\nClass Probabilities:")
            for i, prob in enumerate(probabilities):
                print(f"  Digit {i}: {prob:.4f} ({prob*100:.2f}%)")


if __name__ == "__main__":
    main()
