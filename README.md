# Neural Network for Image Classification

This project implements a neural network for image classification using PyTorch, with primary focus on the CIFAR-10 dataset and animal classification.

## Table of Contents
- [Project Overview](#project-overview)
- [Features](#features)
- [File Structure](#file-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)

## Project Overview

This project contains a complete neural network implementation for image classification tasks. It includes custom dataset classes, neural network models, and training pipelines for classifying images from the CIFAR-10 dataset and animal images.

## Features

- Custom dataset classes for CIFAR-10 and animal image classification
- Simple yet effective neural network architecture
- Training pipeline with evaluation metrics
- Support for GPU acceleration
- Data loading with batching and shuffling

## File Structure

```
Neural Network/
├── cifar10_dataset.py    # Custom CIFAR-10 dataset implementation
├── dataloader_cifar.py   # CIFAR-10 data loading utilities
├── dataset.py           # General dataset classes (CIFAR-10 and Animal)
├── models.py            # Neural network model definitions
├── test_data_animals.py # Animal dataset implementation
├── test.py              # Test script for CIFAR-10
├── train_neuralnetwork.py # Training pipeline
├── README.md            # This file
└── data/                # Data directory
    └── cifar-10-batches-py/ # CIFAR-10 dataset files
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Neural Network
```

2. Install required dependencies:
```bash
pip install torch torchvision torchaudio
pip install numpy opencv-python pillow scikit-learn
```

## Usage

### 1. Prepare Datasets

First, ensure you have the CIFAR-10 dataset in the `data/cifar-10-batches-py/` directory. You can download it automatically using PyTorch:

```python
from torchvision.datasets import CIFAR10
dataset = CIFAR10(root='./data', train=True, download=True)
```

### 2. Training

To train the neural network on CIFAR-10:

```bash
python train_neuralnetwork.py
```

This will:
- Load the CIFAR-10 training and testing datasets
- Initialize the neural network model
- Train for 100 epochs
- Evaluate the model and print classification reports

### 3. Custom Dataset Usage

You can also use custom datasets by modifying the dataset classes in `dataset.py`.

For animal classification:
- Organize your animal images in the `data/animals/` directory
- Create subdirectories for each animal category
- Use the `AnimalDataset` class in `dataset.py`

## Model Architecture

The neural network is a simple feedforward network with the following architecture:

```
Input: (batch_size, 3, 32, 32) - CIFAR-10 images
├── Flatten: (batch_size, 3072)
├── Linear (3072 → 256) + ReLU
├── Linear (256 → 512) + ReLU
├── Linear (512 → 1024) + ReLU
├── Linear (1024 → 512) + ReLU
├── Linear (512 → num_classes) + ReLU
└── Output: (batch_size, 10) for CIFAR-10
```

## Dataset

### CIFAR-10
- 60,000 32x32 color images
- 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)
- 50,000 training images, 10,000 test images

### Animal Dataset
- Custom dataset with 10 animal categories:
  - butterfly, cat, chicken, cow, dog, elephant, horse, sheep, spider, squirrel
- Images organized in category-specific folders

## Training Configuration

- **Optimizer**: SGD with momentum (0.9) and learning rate 1e-3
- **Loss Function**: CrossEntropyLoss
- **Batch Size**: 64
- **Epochs**: 100
- **GPU Support**: Enabled when available

## Performance Metrics

The training script outputs classification reports showing:
- Precision, recall, and F1-score for each class
- Overall accuracy
- Support (number of samples) for each class

## Customization

To adapt the model for different datasets:
1. Modify the `num_classes` parameter in the model initialization
2. Adjust the dataset loading in `train_neuralnetwork.py`
3. Update the transforms and preprocessing as needed

## Contributing

Feel free to fork this repository and submit pull requests for improvements.

