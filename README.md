# Neural Network Classification — MNIST and CelebA

An academic exploration of neural network architectures, including shallow networks and convolutional classifiers.

## Architecture

```mermaid
flowchart TD
 A[MNIST MAT dataset] --> B[NumPy preprocessing]
 B --> C[Shallow neural network]
 C --> D[SciPy optimization]
 D --> E[Train validation test accuracy]
 F[Torchvision MNIST] --> G[DataLoader]
 G --> H[Two convolutional layers]
 H --> I[Fully connected classifier]
 I --> J[Cross entropy and Adam]
 J --> K[Test accuracy and confusion matrix]
```

## Implementation

| Script | Scope |
| --- | --- |
| nnScript.py | NumPy and SciPy shallow neural network, sigmoid, objective function and prediction |
| cnnScript.py | PyTorch MNIST CNN, training loop and test evaluation |
| deepnnScript.py | Additional deep network experiment |
| facennScript.py | Additional face classification experiment |
| mnist_all.mat | Local MNIST data |

The CNN script uses batch sizes 64 for training and 256 for testing. It contains two convolutional and two fully connected layers and uses Adam with cross-entropy loss.

## Setup

Use Python with NumPy, SciPy, PyTorch, torchvision, matplotlib and scikit-learn. Run from the repository root so relative dataset paths resolve. Inspect the additional face-classification scripts for dataset requirements before running them.

```bash
python nnScript.py
python cnnScript.py
```

## Evaluation and limitations

The shallow model reports training, validation and test accuracy; the CNN provides test accuracy, average loss and confusion-matrix visualization. Earlier README metrics are historical reported values, not independently reproduced in this review. Face-classification data availability and exact experimental results require further verification. Training was not executed.

**Author:** [Lokesh Kanna Rajaram](https://github.com/Lokeshkanna7)
