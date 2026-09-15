"""Code for my LOB forecasting project; the notebooks use it step by step.

    data        loading the files and checking the data contract
    config      reading and checking config.yaml
    transforms  top of book, fills, the rebuilt book, clock grid, targets
    stats       statistics for autocorrelated series
    features    features at every grid row and their scaling
    dataset     walk-forward folds: features, targets and scaling per fold
    models      baselines, linear models and XGBoost
    sequence    a shallow DeepLOB (PyTorch)
    metrics     metrics with block-bootstrap intervals
    strategy    the trading rule
"""
