# Shrink or Sink – Image Classification Model

## Overview

This project implements a lightweight convolutional neural network (CNN) designed for efficient image classification under strict model size constraints. The goal is to achieve the best possible accuracy while keeping the trained model compact and portable.

## Project Structure

```
shrink/
├── model.py          # Neural network architecture
├── train.py          # Script to train the model
├── test.py           # Script to evaluate the model
├── model.pth         # Trained model weights
├── requirements.txt  # Python dependencies
└── README.md         # Project documentation
```

## Model Architecture

The model, `ShrinkNet`, is a custom CNN built using PyTorch. It consists of:

* Convolutional layers for feature extraction
* ReLU activations for non-linearity
* MaxPooling layers for spatial reduction
* Fully connected layers for classification

The architecture is designed to balance accuracy and model size, ensuring the final model remains under the required memory limits.

## Training the Model

To train the model from scratch, run:

```bash
python train.py --data_dir ./data --epochs 20 --batch_size 64
```

This script will:

1. Load and preprocess the dataset
2. Train the CNN over multiple epochs
3. Save the trained model as `model.pth`

## Evaluating the Model

To evaluate the trained model on the test dataset:

```bash
python test.py --data_dir ./data --model_path model.pth
```

The script will load the saved weights and report the final test accuracy.

## Results

* **Training Accuracy:** ~60%
* **Test Accuracy:** 53.23%
* **Model Size:** 137 KB

## Requirements

Install dependencies using:

```bash
pip install -r requirements.txt
```

Main libraries used:

* PyTorch
* Torchvision
* NumPy
* Pillow

## Reproducibility

The project is fully reproducible. Running `train.py` will regenerate the model, and `test.py` will produce the same evaluation pipeline using the saved weights.

## Usage Notes

* Ensure the dataset is placed in a `data/` directory before training or testing.
* The code automatically detects whether to use CPU or GPU.

## Author

Developed as part of the **Shrink or Sink** model compression challenge.
