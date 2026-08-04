# PyTorch CNN — MNIST Digit Classification

A clean **Convolutional Neural Network** (CNN) built with **PyTorch** that achieves >99 % accuracy on the MNIST handwritten digit dataset.

## Architecture

```
Input (1×28×28)
  → Conv2d(32) + BN + ReLU + MaxPool  → 32×14×14
  → Conv2d(64) + BN + ReLU + MaxPool  → 64×7×7
  → Flatten → Linear(256) → ReLU → Dropout
  → Linear(10)  ← 10 digit classes
```

## Project Structure

The project is organized as follows:

- `src/model.py`: defines the CNN architecture.
- `src/data.py`: builds the MNIST dataloaders and preprocessing pipeline.
- `src/training.py`: contains training, evaluation, and model saving logic.
- `main.py`: the main entry point that wires everything together.
- `tests/test_mnist_cnn.py`: a simple smoke test for the model output shape.

## What does this project tackle:
- Designing CNN architectures with `nn.Sequential`
- Batch normalization and dropout for regularization
- Training loops with `DataLoader`
- Learning rate scheduling with `StepLR`
- Saving and loading model weights

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The MNIST dataset (~11 MB) is downloaded automatically to `data/`.

## Expected Output

```
Using device: cpu
Epoch 1/5  loss=0.1821  test_acc=0.9872
Epoch 2/5  loss=0.0542  test_acc=0.9914
...
Epoch 5/5  loss=0.0281  test_acc=0.9932
Model saved to cnn_mnist.pth
```
