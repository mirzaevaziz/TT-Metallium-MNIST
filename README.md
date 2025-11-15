# MNIST MLP Classification

A complete PyTorch implementation of a Multi-Layer Perceptron (MLP) for MNIST digit classification with comprehensive documentation explaining every architectural decision.

## 📚 Documentation

- **[README.md](README.md)** - Quick start guide and usage (this file)
- **[ARCHITECTURE.md](ARCHITECTURE.md)** - Complete technical explanation of architecture decisions, layer configurations, and parameter choices
- **[USAGE.py](USAGE.py)** - Interactive usage guide with all commands

## Project Structure

```
TT-Metallium-MNIST/
├── model.py              # MLP model architecture (fully documented)
├── data_loader.py        # Data loading and preprocessing (normalization explained)
├── train.py              # Training script
├── inference.py          # Inference pipeline
├── analyze.py            # Model architecture analysis
├── visualize.py          # Training visualization
├── quickstart.py         # Quick demo script
├── ARCHITECTURE.md       # ★ Complete architecture explanation
├── USAGE.py              # Complete usage guide
├── requirements.txt      # Python dependencies
├── README.md             # This file
└── checkpoints/          # Saved models (created during training)
```

## Features

### Model Architecture

- **Multi-Layer Perceptron** with configurable hidden layers
- Default architecture: 784 → 512 → 256 → 128 → 10
- ReLU activations and Dropout (p=0.2) regularization
- Total parameters: **567,434** (detailed breakdown in ARCHITECTURE.md)
- **[See ARCHITECTURE.md](ARCHITECTURE.md)** for complete explanation of:
  - Why 512, 256, 128? (geometric reduction rationale)
  - Where normalization constants come from (0.1307, 0.3081)
  - Parameter calculations and memory requirements
  - Design decisions and alternatives considered

### Input Pipeline

- **MNIST Dataset** automatic download and loading
- **Preprocessing**: Normalization (mean=0.1307, std=0.3081)
  - *See ARCHITECTURE.md for explanation of these values*
- **Flattening**: 28×28 images to 784-dimensional vectors
- **Batch processing** with configurable batch size

### Training

- Adam optimizer with configurable learning rate
- Cross-entropy loss function
- Progress tracking with tqdm
- Automatic checkpointing (best model + final model)
- Training history logging (JSON format)

### Inference

- Single image and batch prediction
- Confidence scores and probability distributions
- Support for various input formats (PIL, NumPy, file paths)
- Visualization of predictions

### Analysis Tools

- Layer dimension analysis
- Parameter counting
- Forward pass testing
- Architecture comparison

## Installation

1. **Create virtual environment** (already created):

```bash
source venv/bin/activate.fish
```

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Analyze Model Architecture

View the model structure and layer dimensions:

```bash
# Basic architecture info
python analyze.py

# Analyze layer dimensions
python analyze.py --dimensions

# Test forward pass
python analyze.py --test

# Compare different architectures
python analyze.py --compare

# Run all analyses
python analyze.py --all

# Analyze a trained model
python analyze.py --model checkpoints/best_model.pth
```

### 2. Train the Model

Train the MLP on MNIST dataset:

```bash
python train.py
```

The training script will:

- Download MNIST dataset (if not already present)
- Create the model architecture
- Train for 10 epochs (default)
- Save checkpoints to `./checkpoints/`
- Log training history

Training output includes:

- Real-time progress bars
- Train/test loss and accuracy
- Best model checkpointing
- Configuration saving

### 3. Run Inference

Predict digits from images:

```bash
# Single image prediction
python inference.py --image path/to/image.png

# With visualization
python inference.py --image path/to/image.png --visualize

# Save visualization
python inference.py --image path/to/image.png --visualize --output prediction.png

# Batch prediction (directory)
python inference.py --image path/to/directory/

# Use custom model
python inference.py --image path/to/image.png --model checkpoints/final_model.pth

# Use GPU
python inference.py --image path/to/image.png --device cuda
```

### 4. Load MNIST Dataset

```python
from data_loader import MNISTDataModule

# Create data module
data_module = MNISTDataModule(batch_size=64, normalize=True)
data_module.setup()

# Get data loaders
train_loader = data_module.train_loader
test_loader = data_module.test_loader

# Visualize samples
data_module.visualize_samples(num_samples=10)
```

### 5. Use Preprocessor

```python
from data_loader import MNISTPreprocessor
import numpy as np

# Create preprocessor
preprocessor = MNISTPreprocessor(flatten=True, normalize=True)

# Preprocess single image
image = np.random.rand(28, 28)  # Example image
tensor = preprocessor.preprocess_single(image)

# Preprocess batch
images = [np.random.rand(28, 28) for _ in range(10)]
batch = preprocessor.preprocess_batch(images)
```

### 6. Custom Training

```python
import torch
from model import create_model
from data_loader import MNISTDataModule
from train import Trainer

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data_module = MNISTDataModule(batch_size=64)
data_module.setup()

# Create model
model = create_model(
    input_size=784,
    hidden_sizes=[512, 256, 128],
    num_classes=10,
    device=device
)

# Create trainer
trainer = Trainer(
    model=model,
    train_loader=data_module.train_loader,
    test_loader=data_module.test_loader,
    device=device,
    learning_rate=0.001
)

# Train
trainer.train(num_epochs=10)
```

## Model Architecture Details

### Input Layer

- **Size**: 784 (28×28 flattened image)
- **Format**: Normalized pixel values

### Hidden Layers

1. **Layer 1**: 784 → 512 + ReLU + Dropout(0.2)
2. **Layer 2**: 512 → 256 + ReLU + Dropout(0.2)
3. **Layer 3**: 256 → 128 + ReLU + Dropout(0.2)

### Output Layer

- **Size**: 10 (digits 0-9)
- **Activation**: Softmax (applied during inference)

### Total Parameters

- **Default**: ~657,290 parameters
- **Breakdown**:
  - Layer 1: 401,920 params
  - Layer 2: 131,328 params
  - Layer 3: 32,896 params
  - Output: 1,290 params

## Data Preprocessing

### Normalization

- **Mean**: 0.1307
- **Std**: 0.3081
- Applied to all pixel values

### Image Format

- **Input**: 28×28 grayscale images
- **Preprocessing**: Convert to tensor → Normalize
- **Model input**: Flattened to 784-dimensional vector or kept as (1, 28, 28)

### Batch Processing

- Supports single images and batches
- Automatic shape handling
- GPU acceleration support

## Expected Results

After training for 10 epochs with default settings:

- **Training Accuracy**: ~99%
- **Test Accuracy**: ~97-98%
- **Training Time**: ~5-10 minutes (CPU), ~1-2 minutes (GPU)

## Configuration

Default training configuration (`train.py`):

```python
config = {
    'batch_size': 64,
    'learning_rate': 0.001,
    'num_epochs': 10,
    'hidden_sizes': [512, 256, 128],
    'save_dir': './checkpoints'
}
```

Modify these values to experiment with different architectures and hyperparameters.

## Saved Files

After training, the following files are created:

```
checkpoints/
├── best_model.pth           # Best model (highest test accuracy)
├── final_model.pth          # Final model after all epochs
├── training_history.json    # Loss and accuracy curves
└── config.json             # Training configuration
```

## Dependencies

- `torch>=2.0.0` - PyTorch framework
- `torchvision>=0.15.0` - Vision datasets and transforms
- `numpy>=1.24.0` - Numerical operations
- `matplotlib>=3.7.0` - Visualization
- `tqdm>=4.65.0` - Progress bars
- `Pillow` - Image processing (via torchvision)

## License

This project is for educational purposes.

## Notes

- The lint errors about imports are expected until dependencies are installed
- MNIST dataset will be downloaded automatically on first run
- Model checkpoints can be large (~2-3 MB each)
- Use GPU for faster training if available
