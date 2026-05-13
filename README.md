# Part 1: Neural Network Fundamentals and Training Behavior Analysis

## Overview
This project builds and analyzes a feed-forward neural network to predict customer churn using a structured dataset. The focus is on understanding how neural networks learn through forward pass, loss calculation, backpropagation, and parameter updates.

## Dataset
- **File:** `customer_churn_nn.csv`
- **Rows:** 2000 | **Columns:** 17
- **Target:** `churn` (1 = churned, 0 = retained)
- **Class imbalance:** 31 churned (1.55%) vs 1969 retained (98.45%)

## Project Structure
```
part-1-neural-network-analysis/
├── README.md
├── notebook.ipynb          ← Main analysis notebook
├── requirements.txt        ← Python dependencies
└── results/
    ├── task1_exploration.png        ← EDA charts
    ├── task4_evaluation.png         ← Training curves + confusion matrix
    ├── task5_comparison.png         ← Hyperparameter comparison charts
    ├── model_comparison_table.csv   ← Experiment results (data)
    └── model_comparison_table.png   ← Experiment results (visual table)
```

## Setup & Run
```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

## Key Findings
- The dataset is heavily imbalanced (1.55% churn rate); class weights were applied during training
- The **Deep architecture** [64, 32, 16] achieved the best F1 for the churn class (0.31)
- **Low learning rate** (0.0001) severely underfit — accuracy stuck at ~61%
- **High learning rate** (0.01) converged quickly but showed unstable validation loss
- All models show signs of mild overfitting due to the extreme class imbalance
