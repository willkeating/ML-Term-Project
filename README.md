# ML-Term-Project

CSI 436/536 - Machine Learning, Fall 2026

## Overview

This project compares Gradient Descent, Stochastic Gradient Descent,
Momentum, and Adam using a linear regression model to predict
Formula 1 lap times.

We evaluate learning rates, convergence speed, prediction accuracy,
weight initialization, and computational efficiency.

## Dataset

Data was collected from the 2024 Bahrain Grand Prix using the OpenF1 API.

Both the original and cleaned datasets are included:

- `bahrain_2024_laps.csv` - Original lap data
- `bahrain_2024_clean.csv` - Cleaned dataset used for training

No additional data collection or API access is required.

## Running the Project

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

Run the experiments:

```bash
python main.py
```

Close each graph window to continue execution.

## Project Files

- `main.py` - Data preprocessing, learning-rate testing, model
  evaluation, initialization testing, and graph generation.
- `train.py` - Linear regression model, loss function, gradients,
  and optimizer implementations.
- `requirements.txt` - Required Python packages.
- `.png` files - Experimental results and figures used in the report.

## Reproducibility

A fixed random seed of 42 is used for data splitting,
SGD shuffling, and random weight initialization.

Execution times may vary depending on hardware.