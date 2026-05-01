import os
import yaml
from typing import Any, Dict, Optional
from pathlib import Path


_global_config: Optional[Dict[str, Any]] = None


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    global _global_config
    
    if config_path is None:
        config_path = os.environ.get("NEURAL_CINEMA_CONFIG", "config.yaml")
    
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    _global_config = config
    return config


def get_config() -> Dict[str, Any]:
    global _global_config
    
    if _global_config is None:
        _global_config = load_config()
    
    return _global_config


def update_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    global _global_config
    
    if _global_config is None:
        _global_config = load_config()
    
    def deep_update(base: Dict, updates: Dict) -> Dict:
        for key, value in updates.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                base[key] = deep_update(base[key], value)
            else:
                base[key] = value
        return base
    
    _global_config = deep_update(_global_config.copy(), updates)
    return _global_config
