# DeepMarket

A web application that uses LSTM neural networks to forecast stock prices. The model trains on historical OHLCV data from Yahoo Finance and generates 5-day price predictions.

![Dashboard](static/screenshots/home.png)

## Requirements

- Python 3.9+
- pip

## Setup

```bash
pip install -r requirements.txt
python app.py
```

The server runs on `http://localhost:5001`.

## How It Works

The LSTM model takes 60 days of price history as input, along with technical indicators (10-day MA, 20-day MA, RSI), and outputs predicted daily returns for the next 5 trading days. These returns are converted back to price forecasts.

Models are stored in the `stock_models/` directory and retrain automatically after 7 days. Training runs in a background thread to avoid blocking the web server.

## Model Architecture

The network is a 2-layer LSTM with 64 hidden units, followed by a fully connected head with dropout. Input features are normalized using MinMaxScaler.

| Parameter | Value |
|-----------|-------|
| Sequence length | 60 days |
| Hidden size | 64 |
| LSTM layers | 2 |
| Dropout | 0.2 |
| Output | 5-day returns |
| Loss function | Smooth L1 |
| Optimizer | Adam (lr=0.001) |

Training uses early stopping with patience of 10 epochs and learning rate reduction on plateau.

## Model Registry

Each trained model is versioned and stored with its scaler and metrics:

```
stock_models/
  GOOG/
    v_2026-01-15_003235/
      model.pth        # PyTorch state dict
      scaler.pkl       # Fitted MinMaxScaler
      metrics.json     # Evaluation results
      config.json      # Hyperparameters
  registry.json        # Index of all models
```

Example `metrics.json`:

```json
{
  "mae": 0.7420247575225286,
  "directional_accuracy": 60.63829787234043,
  "validation_samples": 188,
  "training_loss": 0.46432355434998224,
  "epochs_trained": 27,
  "trained_at": "2026-01-15T11:25:22.168125"
}
```

- `mae`: Mean absolute error of predicted vs actual daily returns (in percentage points)
- `directional_accuracy`: Percentage of predictions that correctly forecast up/down movement
- `validation_samples`: Number of sequences in the held-out validation set

## API

**GET /stock-data/\<ticker\>**

Returns historical OHLCV data. Accepts a `period` query parameter: `1w`, `1m`, `6m`, `1y`, `5y`, or `max`.

**GET /predict/\<ticker\>**

Returns 5-day price predictions, model metrics, and a history of past predictions compared against actual prices.

Example response:

```json
{
  "predictions": [
    {"Date": "2026-01-16", "Close": 198.45},
    {"Date": "2026-01-17", "Close": 199.12}
  ],
  "model_metrics": {
    "mae": 0.7420247575225286,
    "directional_accuracy": 60.63829787234043
  },
  "prediction_history": [...],
  "stock_name": "Alphabet Inc.",
  "timestamp": "2026-01-15T11:30:00"
}
```

## Notes

- Predictions are for informational purposes only. This is not investment advice.
- The model uses a 90/10 train/validation split.
- Extreme daily moves are clipped to +/-5% to prevent outliers from distorting outputs.
