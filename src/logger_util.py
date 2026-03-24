import logging
import json
from logging import handlers

class JsonFormatter(logging.Formatter):
    def format(self, record):
        # Build a simple dict with desired fields
        log_record = {
            "time": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        # If extra dict is passed via 'extra', merge it
        if isinstance(record.msg, dict):
            log_record.update(record.msg)
        return json.dumps(log_record)

def get_logger(name: str = "simulation", log_file: str = "simulation.log") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured
    logger.setLevel(logging.INFO)
    handler = handlers.RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    # Also output to console for immediate feedback
    console = logging.StreamHandler()
    console.setFormatter(JsonFormatter())
    logger.addHandler(console)
    return logger
