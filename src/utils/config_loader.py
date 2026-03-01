                                                              
                               
                                                              

import os
import yaml
import logging
from pathlib import Path
from typing import Optional, List

logger = logging.getLogger(__name__)


def load_config(config_path: Optional[str] = None) -> dict:
    """Load YAML configuration file."""
    if config_path is None:
        resolved = Path(__file__).parent.parent.parent / "config.yaml"
    else:
        resolved = Path(config_path)
    
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    
    with open(resolved, "r") as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Configuration loaded from {resolved}")
    return config


def setup_directories(config: dict):
    """Create all required project directories."""
    paths = config.get("paths", {})
    for key, path in paths.items():
        os.makedirs(path, exist_ok=True)
        logger.info(f"Directory ensured: {path}")


def setup_logging(config: dict):
    """Configure project-wide logging."""
    log_config = config.get("logging", {})
    level = getattr(logging, log_config.get("level", "INFO"))
    
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    
    if log_config.get("log_to_file", False):
        log_dir = config.get("paths", {}).get("logs_dir", "logs/")
        os.makedirs(log_dir, exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join(log_dir, "automl_cv.log")))
    
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )
    logger.info("Logging configured successfully")


def get_device(config: dict) -> str:
    """Determine compute device (CPU/GPU)."""
    import tensorflow as tf
    
    device_pref = config.get("training", {}).get("device", "auto")
    
    if device_pref == "auto":
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            logger.info(f"GPU detected: {gpus[0].name}")
            return "gpu"
        else:
            logger.info("No GPU detected, using CPU")
            return "cpu"
    return device_pref
