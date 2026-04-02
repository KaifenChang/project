# Fourier Neural Operator for 1D Burgers' Equation

Reproduction of the Burgers' equation experiments from:

> Li et al., "Fourier Neural Operator for Parametric Partial Differential Equations", ICLR 2021
> ([arXiv:2010.08895](https://arxiv.org/abs/2010.08895))

## Project Structure

```
project/
├── data/
│   ├── generate_burgers.py    # GRF sampling + split-step PDE solver
│   └── generated/             # Generated .pt data files
├── models/
│   ├── fno_1d.py              # Fourier Neural Operator (1D)
│   └── baselines.py           # NN, FCN, PCANN baselines
├── utils/
│   ├── data_utils.py          # Dataset & DataLoader
│   ├── metrics.py             # Relative L2 error, LpLoss
│   └── device.py              # Auto device detection (CUDA/MPS/CPU)
├── train.py                   # Training script (CLI)
├── demo.ipynb                 # Interactive demo notebook
├── figures/                   # Saved plots
└── checkpoints/               # Saved model weights
```

## Setup

```bash
pip install -r requirements.txt
```

## Quick Start

### Option 1: Command Line

```bash
# Generate data (1200 samples at resolution 8192)
python -c "from data.generate_burgers import generate_burgers_data; generate_burgers_data(save_dir='data/generated')"

# Train FNO
python train.py --model fno --resolution 1024 --epochs 500

# Train all models
python train.py --model all --resolution 1024 --epochs 500
```

### Option 2: Jupyter Notebook

Open `demo.ipynb` for an interactive walkthrough with visualization.

## Models

| Model | Description | Paper Error (s=1024) |
|-------|-------------|---------------------|
| **FNO** | Fourier Neural Operator (k_max=16, width=64, 4 layers) | 0.0160 |
| NN | Point-wise feedforward network | 0.4803 |
| FCN | Fully Convolutional Network (6 residual blocks) | 0.1877 |
| PCANN | PCA autoencoder + MLP (128 components) | 0.0391 |

## Key Implementation Details

- **Data generation**: Gaussian Random Field initial conditions, split-step solver
- **Training**: Adam, LR=1e-3, StepLR (halved every 100 epochs), 500 epochs
- **Loss**: Relative L2 norm
- **Resolution invariance**: FNO trained at one resolution transfers to others
