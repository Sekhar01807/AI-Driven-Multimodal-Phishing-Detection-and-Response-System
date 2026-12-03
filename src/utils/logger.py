"""Logging configuration module for research audit trails and experiment execution."""

import os
import sys
import logging
import logging.config
from pathlib import Path
from typing import Optional


def setup_logging(
    config_path: Optional[str] = "configs/logging.yaml",
    log_dir: str = "logs",
    default_level: int = logging.INFO,
) -> None:
    """Initialize structured logging using configuration file or a safe fallback.
    
    Parameters
    ----------
    config_path : Optional[str]
        Path to the YAML logging configuration file.
    log_dir : str
        Directory where log files are stored. Created if it does not exist.
    default_level : int
        Default fallback logging level.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    if config_path and os.path.exists(config_path):
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            logging.config.dictConfig(config)
            return
        except Exception as e:
            # Fall back to standard basicConfig if yaml parsing or dictConfig encounters an issue
            sys.stderr.write(
                f"[WARN] Failed to load logging configuration from {config_path}: {e}. "
                f"Falling back to basic logging.\n"
            )

    # Robust fallback configuration
    log_file = os.path.join(log_dir, "experiment.log")
    logging.basicConfig(
        level=default_level,
        format="[%(asctime)s] [%(levelname)s] [%(name)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="a", encoding="utf-8"),
        ],
    )


def get_logger(name: str) -> logging.Logger:
    """Retrieve a namespaced logger instance.
    
    Parameters
    ----------
    name : str
        Logger name (typically __name__ of calling module).

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    return logging.getLogger(name)
