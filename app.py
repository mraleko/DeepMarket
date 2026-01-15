import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from flask import Flask, jsonify, request, send_from_directory
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os
import json
from datetime import datetime, date
from threading import Thread, Lock
import time

from model_registry import get_registry, ModelRegistry

app = Flask(__name__, static_folder='static', template_folder='templates')

MODELS_DIR = 'stock_models'
PREDICTIONS_DIR = os.path.join(MODELS_DIR, 'predictions')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PREDICTIONS_DIR, exist_ok=True)

# in-memory storage
MODELS = {}
SCALERS = {}
MODEL_METRICS = {}

PREDICTION_CACHE = {}
CACHE_TTL_SECONDS = 3600
CACHE_LOCK = Lock()

TRAINING_STATUS = {}
TRAINING_LOCK = Lock()


def get_cached_prediction(ticker):
    with CACHE_LOCK:
        if ticker in PREDICTION_CACHE:
            cached = PREDICTION_CACHE[ticker]
            age = time.time() - cached['cached_at']
            if age < CACHE_TTL_SECONDS:
                return cached['data']
    return None


def cache_prediction(ticker, data):
    with CACHE_LOCK:
        PREDICTION_CACHE[ticker] = {
            'data': data,
            'cached_at': time.time()
        }


def clear_prediction_cache(ticker=None):
    with CACHE_LOCK:
        if ticker:
            PREDICTION_CACHE.pop(ticker, None)
        else:
            PREDICTION_CACHE.clear()


def add_technical_indicators(df):
    """Calculate MA and RSI from price data."""
    df = df.copy()
    
    df['MA10'] = df['Close'].rolling(window=10, min_periods=1).mean()
    df['MA20'] = df['Close'].rolling(window=20, min_periods=1).mean()
    
    # RSI
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
    rs = gain / (loss + 1e-9)
    df['RSI'] = 100 - (100 / (1 + rs))
    
    df = df.dropna()
    return df


class StockLSTM(nn.Module):
    """Standard LSTM for price prediction."""
    
    def __init__(self, input_size=8, hidden_size=64, num_layers=2, output_size=5, dropout=0.2):
        super(StockLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_size)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
                # forget gate bias trick
                n = param.size(0)
                param.data[n//4:n//2].fill_(1)
        
        for layer in self.fc:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                layer.bias.data.fill_(0)
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


def create_sequences(data_with_indicators, sequence_length=60, prediction_days=5):
    """
    Build input sequences and target returns.
    Targets are day-over-day pct changes (more stable than absolute prices).
    """
    sequences = []
    targets = []
    close_prices = data_with_indicators['Close'].values
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA10', 'MA20', 'RSI']
    feature_data = data_with_indicators[features].values
    
    for i in range(len(feature_data) - sequence_length - prediction_days + 1):
        seq = feature_data[i:i + sequence_length]
        
        daily_returns = []
        for j in range(prediction_days):
            current_idx = i + sequence_length + j
            
            if j == 0:
                prev_close = close_prices[i + sequence_length - 1]
            else:
                prev_close = close_prices[i + sequence_length + j - 1]
            
            current_close = close_prices[i + sequence_length + j]
            pct_return = (current_close - prev_close) / prev_close * 100
            daily_returns.append(pct_return)
        
        sequences.append(seq)
        targets.append(daily_returns)
    
    return np.array(sequences), np.array(targets)


def evaluate_model(model, scaler, validation_data, sequence_length=60):
    """Run model on held-out data and calculate accuracy metrics."""
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA10', 'MA20', 'RSI']
    val_with_indicators = add_technical_indicators(validation_data)
    
    if len(val_with_indicators) < sequence_length + 5:
        return {'mae': 0, 'directional_accuracy': 0, 'validation_samples': 0}
    
    X_val, y_val = create_sequences(val_with_indicators, sequence_length)
    
    if len(X_val) == 0:
        return {'mae': 0, 'directional_accuracy': 0, 'validation_samples': 0}
    
    n_samples, seq_len, n_features = X_val.shape
    X_val_2d = X_val.reshape(-1, n_features)
    X_val_scaled = scaler.transform(X_val_2d).reshape(n_samples, seq_len, n_features)
    
    y_val = np.clip(y_val, -20, 20)
    
    X_val_tensor = torch.FloatTensor(X_val_scaled)
    with torch.no_grad():
        predictions = model(X_val_tensor).numpy()
    
    mae = np.mean(np.abs(predictions[:, 0] - y_val[:, 0]))
    
    # did we get the direction right?
    pred_direction = predictions[:, 0] > 0
    actual_direction = y_val[:, 0] > 0
    directional_accuracy = np.mean(pred_direction == actual_direction) * 100
    
    return {
        'mae': float(mae),
        'directional_accuracy': float(directional_accuracy),
        'validation_samples': len(X_val)
    }


def train_model(data, sequence_length=60, epochs=100, batch_size=32, patience=10):
    """Train LSTM on historical data. Returns model, scaler, and metrics."""
    
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA10', 'MA20', 'RSI']
    
    n = len(data)
    train_size = int(n * 0.9)
    train_data = data.iloc[:train_size].copy()
    val_data = data.iloc[train_size:].copy()
    
    train_with_indicators = add_technical_indicators(train_data)
    
    if len(train_with_indicators) < sequence_length + 5:
        raise ValueError("Not enough training data")
    
    X_train, y_train = create_sequences(train_with_indicators, sequence_length)
    
    if len(X_train) == 0:
        raise ValueError("Not enough data to create sequences")
    
    scaler = MinMaxScaler()
    n_samples, seq_len, n_features = X_train.shape
    X_train_2d = X_train.reshape(-1, n_features)
    scaler.fit(X_train_2d)
    X_train_scaled = scaler.transform(X_train_2d).reshape(n_samples, seq_len, n_features)
    
    # cap extreme moves
    y_train = np.clip(y_train, -20, 20)
    
    X_train = torch.FloatTensor(X_train_scaled)
    y_train = torch.FloatTensor(y_train)
    
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    model = StockLSTM(input_size=len(features), output_size=5)
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    best_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        scheduler.step(avg_loss)
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    if best_model_state:
        model.load_state_dict(best_model_state)
    
    model.eval()
    
    metrics = evaluate_model(model, scaler, val_data, sequence_length)
    metrics['training_loss'] = float(best_loss)
    metrics['epochs_trained'] = epoch + 1
    
    return model, scaler, metrics


def yfinance_symbol(ticker):
    """Yahoo Finance uses dashes instead of dots."""
    return ticker.replace('.', '-')


def initialize_model(ticker):
    """Load from disk or train a new model."""
    registry = get_registry()
    
    needs_retrain = registry.needs_retraining(ticker, max_age_days=7)
    
    if not needs_retrain:
        result = registry.load_model(ticker, StockLSTM)
        if result:
            model, scaler, metrics = result
            return model, scaler, metrics
    
    yf_ticker = yfinance_symbol(ticker)
    stock = yf.Ticker(yf_ticker)
    
    hist = stock.history(period="10y")
    if hist.empty or len(hist) < 250:
        hist = stock.history(period="max")
    
    if hist.empty:
        raise ValueError(f"No historical data available for {ticker}")
    
    model, scaler, metrics = train_model(hist)
    
    config = {
        'sequence_length': 60,
        'prediction_days': 5,
        'features': ['Open', 'High', 'Low', 'Close', 'Volume', 'MA10', 'MA20', 'RSI']
    }
    registry.save_model(ticker, model, scaler, metrics, config)
    
    clear_prediction_cache(ticker)
    
    return model, scaler, metrics


def get_or_load_model(ticker):
    if ticker not in MODELS or ticker not in SCALERS:
        model, scaler, metrics = initialize_model(ticker)
        MODELS[ticker] = model
        SCALERS[ticker] = scaler
        MODEL_METRICS[ticker] = metrics
    return MODELS[ticker], SCALERS[ticker], MODEL_METRICS.get(ticker, {})


def train_in_background(ticker):
    """Kick off training in a separate thread."""
    with TRAINING_LOCK:
        if ticker in TRAINING_STATUS and TRAINING_STATUS[ticker].get('in_progress'):
            return
        TRAINING_STATUS[ticker] = {'in_progress': True, 'started_at': datetime.now().isoformat()}
    
    def do_train():
        try:
            yf_ticker = yfinance_symbol(ticker)
            stock = yf.Ticker(yf_ticker)
            hist = stock.history(period="10y")
            if hist.empty or len(hist) < 250:
                hist = stock.history(period="max")
            
            if not hist.empty:
                model, scaler, metrics = train_model(hist)
                registry = get_registry()
                config = {'sequence_length': 60, 'prediction_days': 5}
                registry.save_model(ticker, model, scaler, metrics, config)
                
                MODELS[ticker] = model
                SCALERS[ticker] = scaler
                MODEL_METRICS[ticker] = metrics
                clear_prediction_cache(ticker)
        except Exception as e:
            print(f"Background training failed for {ticker}: {e}")
        finally:
            with TRAINING_LOCK:
                TRAINING_STATUS[ticker] = {'in_progress': False, 'completed_at': datetime.now().isoformat()}
    
    thread = Thread(target=do_train, daemon=True)
    thread.start()


def is_training(ticker):
    with TRAINING_LOCK:
        return TRAINING_STATUS.get(ticker, {}).get('in_progress', False)


def get_predictions_path(ticker):
    return os.path.join(PREDICTIONS_DIR, f'{ticker.replace("^", "_")}_predictions.json')


def load_prediction_history(ticker):
    path = get_predictions_path(ticker)
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return []


def save_prediction_history(ticker, history):
    path = get_predictions_path(ticker)
    with open(path, 'w') as f:
        json.dump(history, f)


def append_prediction_to_history(ticker, predictions, timestamp):
    history = load_prediction_history(ticker)
    
    for pred in predictions:
        exists = any(
            h['Date'] == pred['Date'] and h.get('timestamp') == timestamp
            for h in history
        )
        if not exists:
            history.append({
                'Date': pred['Date'],
                'predicted_close': pred['Close'],
                'timestamp': timestamp
            })
    
    save_prediction_history(ticker, history)


def enrich_history_with_actuals(ticker, history):
    """Pull actual closing prices from yahoo and compare to predictions."""
    if not history:
        return []
    
    dates = sorted(set(h['Date'] for h in history))
    yf_ticker = yfinance_symbol(ticker)
    stock = yf.Ticker(yf_ticker)
    
    try:
        min_date = min(dates)
        max_date = max(dates)
        hist = stock.history(
            start=(pd.to_datetime(min_date) - pd.Timedelta(days=10)).strftime('%Y-%m-%d'),
            end=(pd.to_datetime(max_date) + pd.Timedelta(days=2)).strftime('%Y-%m-%d')
        )
        hist = hist.reset_index()
        hist['Date'] = hist['Date'].dt.strftime('%Y-%m-%d')
        close_map = {row['Date']: row['Close'] for _, row in hist.iterrows()}
        trading_dates = sorted(close_map.keys())
    except Exception:
        close_map = {}
        trading_dates = []
    
    enriched = []
    for h in history:
        actual = close_map.get(h['Date'])
        predicted = h['predicted_close']
        
        pct_change = None
        try:
            prev_date = None
            for d in reversed(trading_dates):
                if d < h['Date']:
                    prev_date = d
                    break
            if prev_date and prev_date in close_map:
                prev_close = close_map[prev_date]
                pct_change = ((predicted - prev_close) / prev_close) * 100
        except Exception:
            pass
        
        enriched.append({
            'Date': h['Date'],
            'predicted_close': predicted,
            'actual_close': float(actual) if actual is not None and not pd.isna(actual) else None,
            'timestamp': h.get('timestamp'),
            'pct_change_from_last': pct_change
        })
    
    return enriched


# routes

@app.route('/')
def serve_index():
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/stock-data/<ticker>')
def get_stock_data(ticker):
    period_map = {
        '1w': '7d',
        '1m': '1mo',
        '6m': '6mo',
        '1y': '1y',
        '5y': '5y',
        'max': 'max'
    }
    
    try:
        period = request.args.get('period', '6m')
        yf_period = period_map.get(period, '6mo')
        
        yf_ticker = yfinance_symbol(ticker)
        stock = yf.Ticker(yf_ticker)
        hist = stock.history(period=yf_period)
        
        if hist.empty:
            return jsonify({'error': 'No data available for this period'}), 400
        
        hist.index = hist.index.strftime('%Y-%m-%d')
        return jsonify(hist.reset_index().to_dict('records'))
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/predict/<ticker>')
def predict_stock(ticker):
    try:
        cached = get_cached_prediction(ticker)
        if cached:
            return jsonify(cached)
        
        if is_training(ticker):
            return jsonify({
                'status': 'training',
                'message': 'Model is being retrained. Please wait...'
            })
        
        model, scaler, metrics = get_or_load_model(ticker)
        
        yf_ticker = yfinance_symbol(ticker)
        stock = yf.Ticker(yf_ticker)
        hist = stock.history(period='1y')
        
        if hist.empty or len(hist) < 65:
            return jsonify({'error': 'Not enough data to make predictions'}), 400
        
        features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA10', 'MA20', 'RSI']
        hist_with_indicators = add_technical_indicators(hist)
        
        feature_data = hist_with_indicators[features].values
        scaled_data = scaler.transform(feature_data)
        
        last_close = hist_with_indicators['Close'].values[-1]
        
        sequence_length = 60
        last_sequence = scaled_data[-sequence_length:]
        x = torch.FloatTensor(last_sequence).unsqueeze(0)
        
        with torch.no_grad():
            predicted_returns = model(x).numpy()[0]
        
        predicted_returns = np.clip(predicted_returns, -5, 5)
        
        # convert pct returns back to prices
        predictions = []
        current_price = last_close
        for daily_return in predicted_returns:
            current_price = current_price * (1 + daily_return / 100)
            predictions.append(float(current_price))
        
        last_date = hist_with_indicators.index[-1]
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=5,
            freq='B'
        )
        
        prediction_data = [
            {'Date': date.strftime('%Y-%m-%d'), 'Close': round(price, 2)}
            for date, price in zip(future_dates, predictions)
        ]
        
        timestamp = pd.Timestamp.now().isoformat()
        append_prediction_to_history(ticker, prediction_data, timestamp)
        
        raw_history = load_prediction_history(ticker)
        enriched_history = enrich_history_with_actuals(ticker, raw_history)
        
        try:
            info = stock.info
            stock_name = info.get('shortName') or info.get('longName') or ticker
        except:
            stock_name = ticker
        
        registry = get_registry()
        if registry.needs_retraining(ticker):
            train_in_background(ticker)
        
        response_data = {
            'predictions': prediction_data,
            'prediction_history': enriched_history,
            'timestamp': timestamp,
            'stock_name': stock_name,
            'model_metrics': metrics
        }
        
        cache_prediction(ticker, response_data)
        
        return jsonify(response_data)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True, port=5001)
