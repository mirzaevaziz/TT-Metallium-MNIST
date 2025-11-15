#!/usr/bin/env python3
"""
Complete usage examples for MNIST MLP project.
Run this file to see all available commands and examples.
"""


def print_usage():
    """Print comprehensive usage guide."""

    print(
        """
╔══════════════════════════════════════════════════════════════════════════════╗
║                     MNIST MLP - Complete Usage Guide                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

📁 PROJECT STRUCTURE:
────────────────────────────────────────────────────────────────────────────────
  model.py          - MLP architecture definition
  data_loader.py    - Data loading and preprocessing
  train.py          - Training script
  inference.py      - Inference pipeline
  analyze.py        - Architecture analysis tools
  visualize.py      - Visualization utilities
  quickstart.py     - Quick demo script
  requirements.txt  - Python dependencies

🚀 QUICK START:
────────────────────────────────────────────────────────────────────────────────

1. Test Setup (already done):
   python quickstart.py

2. Train Model:
   python train.py
   
   Expected output:
   - Training for 10 epochs (~5-10 minutes on CPU)
   - Best model saved to: checkpoints/best_model.pth
   - Final model saved to: checkpoints/final_model.pth
   - Training history: checkpoints/training_history.json

3. Analyze Results:
   python analyze.py --model checkpoints/best_model.pth

4. Visualize Training:
   python visualize.py --all

📊 DETAILED USAGE:
────────────────────────────────────────────────────────────────────────────────

🔍 MODEL ARCHITECTURE ANALYSIS:

  # Basic architecture info
  python analyze.py

  # Analyze layer dimensions and data flow
  python analyze.py --dimensions

  # Test forward pass with different input shapes
  python analyze.py --test

  # Compare different architecture configurations
  python analyze.py --compare

  # Run all analyses
  python analyze.py --all

  # Analyze trained model
  python analyze.py --model checkpoints/best_model.pth --all

────────────────────────────────────────────────────────────────────────────────

🎓 TRAINING:

  # Basic training (10 epochs, default settings)
  python train.py

  The training script:
  - Downloads MNIST dataset automatically
  - Creates MLP with 567K parameters
  - Trains for 10 epochs
  - Saves best model based on test accuracy
  - Logs training history to JSON

  Expected results after 10 epochs:
  - Training Accuracy: ~99%
  - Test Accuracy: ~97-98%

────────────────────────────────────────────────────────────────────────────────

🔮 INFERENCE:

  # Single image prediction with details
  python inference.py --image path/to/digit.png

  # Visualize prediction with probability distribution
  python inference.py --image path/to/digit.png --visualize

  # Save visualization
  python inference.py --image path/to/digit.png --visualize --output result.png

  # Batch prediction (process entire directory)
  python inference.py --image path/to/images_folder/

  # Use specific model
  python inference.py --image digit.png --model checkpoints/final_model.pth

  # Use GPU if available
  python inference.py --image digit.png --device cuda

────────────────────────────────────────────────────────────────────────────────

📈 VISUALIZATION:

  # Plot training history (loss and accuracy curves)
  python visualize.py --history

  # Visualize model predictions on test samples
  python visualize.py --predictions

  # Visualize layer weights
  python visualize.py --weights

  # Generate confusion matrix (requires scikit-learn)
  python visualize.py --confusion

  # Generate all visualizations
  python visualize.py --all

  # Use specific model
  python visualize.py --all --model checkpoints/best_model.pth

────────────────────────────────────────────────────────────────────────────────

💻 PROGRAMMATIC USAGE:

  1. Create and analyze model:
     
     from model import create_model
     model = create_model()
     model.print_architecture()
     print(f"Parameters: {model.count_parameters():,}")

  2. Load and preprocess data:
     
     from data_loader import MNISTDataModule
     data = MNISTDataModule(batch_size=64)
     data.setup()
     images, labels = data.get_sample_batch('train')

  3. Train custom model:
     
     from train import Trainer
     trainer = Trainer(model, train_loader, test_loader)
     trainer.train(num_epochs=10)

  4. Run inference:
     
     from inference import MNISTInference
     inference = MNISTInference('checkpoints/best_model.pth')
     digit, confidence, probs = inference.predict_with_confidence('image.png')

────────────────────────────────────────────────────────────────────────────────

⚙️  CUSTOMIZATION:

  1. Change architecture (edit train.py):
     
     config = {
         'hidden_sizes': [1024, 512, 256],  # Bigger network
         'learning_rate': 0.001,
         'num_epochs': 20
     }

  2. Different batch size:
     
     data_module = MNISTDataModule(batch_size=128)

  3. Custom preprocessing:
     
     from data_loader import MNISTPreprocessor
     preprocessor = MNISTPreprocessor(flatten=True, normalize=True)

────────────────────────────────────────────────────────────────────────────────

📦 MODEL FILES:

  After training, you'll find:
  
  checkpoints/
  ├── best_model.pth          - Best model (highest test accuracy)
  ├── final_model.pth         - Final model after all epochs
  ├── training_history.json   - Training metrics
  └── config.json            - Training configuration

  Model checkpoint contains:
  - model_state_dict: Trained weights
  - optimizer_state_dict: Optimizer state
  - epoch: Training epoch
  - accuracy: Model accuracy
  - model_config: Architecture details

────────────────────────────────────────────────────────────────────────────────

🎯 TYPICAL WORKFLOW:

  1. Initial Setup:
     python quickstart.py                    # Verify setup

  2. Architecture Analysis:
     python analyze.py --all                 # Understand model

  3. Training:
     python train.py                         # Train model (5-10 min)

  4. Results Analysis:
     python analyze.py --model checkpoints/best_model.pth
     python visualize.py --all              # Generate plots

  5. Inference:
     python inference.py --image test.png --visualize

────────────────────────────────────────────────────────────────────────────────

📝 NOTES:

  • Import errors are expected until dependencies are installed
  • MNIST dataset downloads automatically on first run (~10 MB)
  • Training takes 5-10 minutes on CPU, 1-2 minutes on GPU
  • Model checkpoints are ~2-3 MB each
  • Use GPU for faster training: CUDA will be auto-detected
  • For confusion matrix visualization: pip install scikit-learn seaborn

────────────────────────────────────────────────────────────────────────────────

🆘 TROUBLESHOOTING:

  1. Import errors:
     pip install -r requirements.txt

  2. MNIST download issues:
     - Check internet connection
     - Dataset saves to ./data/ directory

  3. Out of memory:
     - Reduce batch_size in config
     - Use smaller architecture

  4. Low accuracy:
     - Train for more epochs
     - Adjust learning rate
     - Try different architecture

────────────────────────────────────────────────────────────────────────────────

For more information, see README.md
"""
    )


if __name__ == "__main__":
    print_usage()
