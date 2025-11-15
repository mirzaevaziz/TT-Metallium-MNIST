import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


class MNISTPreprocessor:
    """
    MNIST Data Preprocessor - Handles normalization and image transformation.

    ═══════════════════════════════════════════════════════════════════════════
    NORMALIZATION PARAMETERS EXPLANATION
    ═══════════════════════════════════════════════════════════════════════════

    Mean: 0.1307
    Std:  0.3081

    WHERE THESE NUMBERS COME FROM:
    ──────────────────────────────────────────────────────────────────────────
    These values are calculated from the MNIST training set (60,000 images).

    Calculation process:
    1. Load all 60,000 training images
    2. Convert pixel values to [0, 1] range (divide by 255)
    3. Calculate mean across ALL pixels: μ = 0.1307
    4. Calculate standard deviation: σ = 0.3081

    These are GLOBAL statistics - computed over the entire training dataset,
    not per-image or per-channel.

    WHY THESE SPECIFIC VALUES?
    ──────────────────────────────────────────────────────────────────────────
    - MNIST images are mostly black background (value 0) with white digits
    - Mean of 0.1307 indicates ~13% of pixels are non-zero (digit pixels)
    - Low mean makes sense: most of image is empty background
    - These are PyTorch's official MNIST normalization constants
    - Used in thousands of published papers and implementations

    NORMALIZATION FORMULA:
    ──────────────────────────────────────────────────────────────────────────
    normalized_pixel = (pixel - mean) / std
    normalized_pixel = (pixel - 0.1307) / 0.3081

    Effect:
    - Original range: [0, 1] (after ToTensor)
    - Normalized range: approximately [-0.42, 2.82]
    - Background (black, value 0): (0 - 0.1307) / 0.3081 = -0.424
    - Digit (white, value 1): (1 - 0.1307) / 0.3081 = 2.821

    WHY NORMALIZE?
    ──────────────────────────────────────────────────────────────────────────
    1. Faster Convergence: Zero-centered data helps gradient descent
    2. Stable Gradients: Prevents exploding/vanishing gradients
    3. Better Initialization: Weights initialized for ~N(0,1) inputs
    4. Consistent Scale: All features have similar magnitude
    5. Standard Practice: Makes results comparable to literature

    ═══════════════════════════════════════════════════════════════════════════
    """

    def __init__(self, flatten=False, normalize=True):
        """
        Initialize the MNIST preprocessor.

        Args:
            flatten (bool):
                If True: Convert 28×28 images to 784-dimensional vectors
                If False: Keep 2D image format (1, 28, 28)
                Default: False (MLP model handles both formats automatically)

            normalize (bool):
                If True: Apply normalization with MNIST mean/std
                If False: Keep pixel values in [0, 1] range (not recommended)
                Default: True (strongly recommended for training stability)
        """
        self.flatten = flatten
        self.normalize = normalize

        # MNIST normalization constants (computed from 60K training images)
        # Source: Official PyTorch MNIST normalization values
        # Citation: torchvision.datasets.MNIST documentation
        self.mean = 0.1307  # Global mean of training set pixel values
        self.std = 0.3081  # Global std of training set pixel values

    def get_transforms(self):
        """
        Build the image transformation pipeline.

        The transformation pipeline processes images in sequence:
        1. ToTensor(): PIL Image or NumPy array → PyTorch Tensor
           - Converts uint8 [0, 255] to float32 [0.0, 1.0]
           - Changes shape from (H, W) to (C, H, W) = (1, 28, 28)
           - Prepares for GPU processing (if available)

        2. Normalize(): Apply z-score normalization (if enabled)
           - Formula: (pixel - mean) / std
           - Centers data around 0 with unit variance
           - Improves training stability and convergence

        Returns:
            torchvision.transforms.Compose: Composed transformation pipeline

        Example:
            >>> preprocessor = MNISTPreprocessor(normalize=True)
            >>> transforms = preprocessor.get_transforms()
            >>> image = PIL.Image.open('digit.png')  # (28, 28) grayscale
            >>> tensor = transforms(image)            # (1, 28, 28), normalized
        """
        transform_list = [transforms.ToTensor()]

        if self.normalize:
            # Apply normalization with MNIST-specific mean and std
            # (mean,) and (std,) are tuples for grayscale (1 channel)
            # For RGB, would be (mean_r, mean_g, mean_b)
            transform_list.append(transforms.Normalize((self.mean,), (self.std,)))

        return transforms.Compose(transform_list)

    def preprocess_single(self, image):
        """
        Preprocess a single MNIST image for model input.

        Handles various input formats and converts them to standardized
        PyTorch tensors ready for model inference.

        Args:
            image (PIL.Image or np.ndarray):
                Single MNIST image in one of these formats:
                - PIL Image: Grayscale, typically (28, 28)
                - NumPy array: uint8 [0-255] or float [0-1], shape (28, 28)

        Returns:
            torch.Tensor: Preprocessed image tensor
                - Shape: (1, 28, 28) if flatten=False
                - Shape: (784,) if flatten=True
                - Values: Normalized if normalize=True

        Example:
            >>> preprocessor = MNISTPreprocessor(normalize=True)
            >>> img_array = np.random.rand(28, 28)  # Simulated image
            >>> tensor = preprocessor.preprocess_single(img_array)
            >>> tensor.shape
            torch.Size([1, 28, 28])
        """
        transform = self.get_transforms()

        # Convert numpy array to PIL Image if necessary
        if isinstance(image, np.ndarray):
            from PIL import Image

            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            image = Image.fromarray(image)

        # Apply transformations
        tensor = transform(image)

        # Flatten if required
        if self.flatten:
            tensor = tensor.view(-1)

        return tensor

    def preprocess_batch(self, images):
        """
        Preprocess a batch of images.

        Args:
            images (list or np.ndarray): Batch of MNIST images

        Returns:
            torch.Tensor: Preprocessed batch tensor
        """
        if isinstance(images, np.ndarray):
            # Convert numpy batch to list of images
            images = [images[i] for i in range(len(images))]

        # Preprocess each image
        tensors = [self.preprocess_single(img) for img in images]

        # Stack into a batch
        batch = torch.stack(tensors)

        return batch

    def denormalize(self, tensor):
        """
        Reverse the normalization for visualization.

        Args:
            tensor (torch.Tensor): Normalized tensor

        Returns:
            torch.Tensor: Denormalized tensor
        """
        if self.normalize:
            return tensor * self.std + self.mean
        return tensor


def load_mnist_dataset(
    root="./data",
    train=True,
    download=True,
    batch_size=64,
    flatten=False,
    normalize=True,
    num_workers=2,
):
    """
    Load and preprocess the MNIST dataset.

    Args:
        root (str): Root directory to store the dataset
        train (bool): Whether to load training or test set
        download (bool): Whether to download the dataset if not available
        batch_size (int): Batch size for DataLoader
        flatten (bool): Whether to flatten images to 784-dim vectors
        normalize (bool): Whether to normalize pixel values
        num_workers (int): Number of workers for data loading

    Returns:
        DataLoader: PyTorch DataLoader for the dataset
        Dataset: The underlying dataset
    """
    # Create preprocessor
    preprocessor = MNISTPreprocessor(flatten=False, normalize=normalize)
    transform = preprocessor.get_transforms()

    # Load dataset
    dataset = datasets.MNIST(
        root=root, train=train, download=download, transform=transform
    )

    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return dataloader, dataset


def get_mnist_stats(dataset):
    """
    Calculate mean and standard deviation of the MNIST dataset.

    Args:
        dataset: MNIST dataset

    Returns:
        tuple: (mean, std)
    """
    loader = DataLoader(dataset, batch_size=len(dataset), num_workers=2)
    data = next(iter(loader))[0]

    mean = data.mean()
    std = data.std()

    return mean.item(), std.item()


class MNISTDataModule:
    """
    Complete data module for MNIST dataset handling.
    """

    def __init__(self, root="./data", batch_size=64, normalize=True, num_workers=2):
        """
        Initialize the data module.

        Args:
            root (str): Root directory to store the dataset
            batch_size (int): Batch size for DataLoader
            normalize (bool): Whether to normalize pixel values
            num_workers (int): Number of workers for data loading
        """
        self.root = root
        self.batch_size = batch_size
        self.normalize = normalize
        self.num_workers = num_workers

        self.train_loader = None
        self.test_loader = None
        self.train_dataset = None
        self.test_dataset = None

        self.preprocessor = MNISTPreprocessor(flatten=False, normalize=normalize)

    def setup(self):
        """
        Set up the training and test datasets.
        """
        # Load training data
        self.train_loader, self.train_dataset = load_mnist_dataset(
            root=self.root,
            train=True,
            download=True,
            batch_size=self.batch_size,
            normalize=self.normalize,
            num_workers=self.num_workers,
        )

        # Load test data
        self.test_loader, self.test_dataset = load_mnist_dataset(
            root=self.root,
            train=False,
            download=True,
            batch_size=self.batch_size,
            normalize=self.normalize,
            num_workers=self.num_workers,
        )

        print(f"Training samples: {len(self.train_dataset)}")
        print(f"Test samples: {len(self.test_dataset)}")
        print(f"Batch size: {self.batch_size}")
        print(f"Number of batches (train): {len(self.train_loader)}")
        print(f"Number of batches (test): {len(self.test_loader)}")

    def get_sample_batch(self, dataset_type="train"):
        """
        Get a sample batch from the dataset.

        Args:
            dataset_type (str): 'train' or 'test'

        Returns:
            tuple: (images, labels)
        """
        loader = self.train_loader if dataset_type == "train" else self.test_loader
        return next(iter(loader))

    def visualize_samples(self, num_samples=10, dataset_type="train"):
        """
        Visualize sample images from the dataset.

        Args:
            num_samples (int): Number of samples to visualize
            dataset_type (str): 'train' or 'test'
        """
        import matplotlib.pyplot as plt

        dataset = self.train_dataset if dataset_type == "train" else self.test_dataset

        fig, axes = plt.subplots(2, 5, figsize=(12, 5))
        axes = axes.ravel()

        for i in range(min(num_samples, 10)):
            img, label = dataset[i]

            # Denormalize for visualization
            img = self.preprocessor.denormalize(img)

            axes[i].imshow(img.squeeze(), cmap="gray")
            axes[i].set_title(f"Label: {label}")
            axes[i].axis("off")

        plt.tight_layout()
        plt.savefig("sample_images.png")
        print(f"Sample images saved to 'sample_images.png'")


if __name__ == "__main__":
    # Example usage
    print("Setting up MNIST data module...")

    data_module = MNISTDataModule(batch_size=64, normalize=True)
    data_module.setup()

    # Get a sample batch
    images, labels = data_module.get_sample_batch("train")
    print(f"\nSample batch:")
    print(f"Images shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Labels: {labels[:10]}")

    # Test preprocessor
    print("\nTesting preprocessor...")
    preprocessor = MNISTPreprocessor(flatten=True, normalize=True)

    # Get a single image
    single_img, single_label = data_module.train_dataset[0]
    print(f"Original image shape: {single_img.shape}")

    # Flatten it
    flattened = single_img.view(-1)
    print(f"Flattened image shape: {flattened.shape}")
    print(f"Pixel value range: [{flattened.min():.3f}, {flattened.max():.3f}]")

    # Visualize samples
    print("\nVisualizing sample images...")
    data_module.visualize_samples(num_samples=10, dataset_type="train")
