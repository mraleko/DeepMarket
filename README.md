# DeepMarket

A web application that uses LSTM neural networks to forecast stock prices. The model trains on historical OHLCV data from Yahoo Finance and generates 5-day price predictions.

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

## API

**GET /stock-data/<ticker>**

Returns historical OHLCV data. Accepts a `period` query parameter: `1w`, `1m`, `6m`, `1y`, `5y`, or `max`.

**GET /predict/<ticker>**

Returns 5-day price predictions, model metrics, and a history of past predictions compared against actual prices.

## Project Structure

```
app.py              # Flask server and LSTM model
model_registry.py   # Versioned model storage
static/
  index.html        # Dashboard UI
  js/app.js         # Chart rendering and API calls
  js/utils.js       # Formatting helpers
  css/style.css     # Styles
stock_models/       # Trained models and prediction history
```

## Notes

- Predictions are for informational purposes only. This is not investment advice.
- The model uses a 90/10 train/validation split.
- Extreme daily moves are clipped to +/-5% to prevent outliers from distorting outputs.
