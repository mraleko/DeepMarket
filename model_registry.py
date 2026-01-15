import os
import json
import pickle
import shutil
import torch
from datetime import datetime
from typing import Optional, Dict, Any, Tuple


class ModelRegistry:
    """Handles saving/loading trained models to disk with version tracking."""
    
    def __init__(self, base_dir: str = 'stock_models'):
        self.base_dir = base_dir
        self.registry_file = os.path.join(base_dir, 'registry.json')
        self.cache_dir = os.path.join(base_dir, 'cache')
        
        os.makedirs(base_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)
        
        self._registry = self._load_registry()
    
    def _load_registry(self) -> Dict:
        if os.path.exists(self.registry_file):
            try:
                with open(self.registry_file, 'r') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return {'models': {}, 'last_updated': None}
    
    def _save_registry(self):
        self._registry['last_updated'] = datetime.now().isoformat()
        with open(self.registry_file, 'w') as f:
            json.dump(self._registry, f, indent=2)
    
    def _get_ticker_dir(self, ticker: str) -> str:
        return os.path.join(self.base_dir, ticker.replace('^', '_'))
    
    def _generate_version_id(self) -> str:
        return datetime.now().strftime('v_%Y-%m-%d_%H%M%S')
    
    def save_model(
        self,
        ticker: str,
        model: torch.nn.Module,
        scaler: Any,
        metrics: Dict[str, float],
        config: Optional[Dict] = None
    ) -> str:
        """Write model, scaler, and metrics to disk. Returns version ID."""
        ticker_dir = self._get_ticker_dir(ticker)
        version_id = self._generate_version_id()
        version_dir = os.path.join(ticker_dir, version_id)
        
        os.makedirs(version_dir, exist_ok=True)
        
        model_path = os.path.join(version_dir, 'model.pth')
        torch.save(model.state_dict(), model_path)
        
        scaler_path = os.path.join(version_dir, 'scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        
        metrics_path = os.path.join(version_dir, 'metrics.json')
        metrics['trained_at'] = datetime.now().isoformat()
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        if config:
            config_path = os.path.join(version_dir, 'config.json')
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
        
        if ticker not in self._registry['models']:
            self._registry['models'][ticker] = {'versions': [], 'latest': None}
        
        self._registry['models'][ticker]['versions'].append(version_id)
        self._registry['models'][ticker]['latest'] = version_id
        self._registry['models'][ticker]['latest_metrics'] = metrics
        self._save_registry()
        
        self._cleanup_old_versions(ticker, keep=3)
        
        return version_id
    
    def _cleanup_old_versions(self, ticker: str, keep: int = 3):
        """Delete old model versions, keeping most recent N."""
        if ticker not in self._registry['models']:
            return
        
        versions = self._registry['models'][ticker]['versions']
        if len(versions) <= keep:
            return
        
        versions_to_remove = versions[:-keep]
        versions_to_keep = versions[-keep:]
        
        ticker_dir = self._get_ticker_dir(ticker)
        for version_id in versions_to_remove:
            version_dir = os.path.join(ticker_dir, version_id)
            if os.path.exists(version_dir):
                shutil.rmtree(version_dir)
        
        self._registry['models'][ticker]['versions'] = versions_to_keep
        self._save_registry()
    
    def get_latest(self, ticker: str) -> Optional[Tuple[str, str, str, Dict]]:
        """Return paths to latest model files, or None if not found."""
        if ticker not in self._registry['models']:
            return None
        
        latest_version = self._registry['models'][ticker].get('latest')
        if not latest_version:
            return None
        
        ticker_dir = self._get_ticker_dir(ticker)
        version_dir = os.path.join(ticker_dir, latest_version)
        
        model_path = os.path.join(version_dir, 'model.pth')
        scaler_path = os.path.join(version_dir, 'scaler.pkl')
        metrics_path = os.path.join(version_dir, 'metrics.json')
        
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            return None
        
        metrics = {}
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
        
        return model_path, scaler_path, latest_version, metrics
    
    def load_model(self, ticker: str, model_class: type) -> Optional[Tuple[torch.nn.Module, Any, Dict]]:
        """Load the most recent model and scaler for a ticker."""
        latest = self.get_latest(ticker)
        if not latest:
            return None
        
        model_path, scaler_path, version_id, metrics = latest
        
        model = model_class()
        model.load_state_dict(torch.load(model_path, weights_only=True))
        model.eval()
        
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        
        return model, scaler, metrics
    
    def get_model_info(self, ticker: str) -> Optional[Dict]:
        if ticker not in self._registry['models']:
            return None
        return self._registry['models'][ticker]
    
    def list_tickers(self) -> list:
        return list(self._registry['models'].keys())
    
    def needs_retraining(self, ticker: str, max_age_days: int = 7) -> bool:
        """True if model is missing or older than max_age_days."""
        info = self.get_model_info(ticker)
        if not info or not info.get('latest_metrics'):
            return True
        
        trained_at = info['latest_metrics'].get('trained_at')
        if not trained_at:
            return True
        
        trained_date = datetime.fromisoformat(trained_at)
        age = datetime.now() - trained_date
        return age.days >= max_age_days


_registry = None

def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry
