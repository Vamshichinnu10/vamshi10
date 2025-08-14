import logging
from typing import Optional

try:
    from rich.logging import RichHandler
    _HAS_RICH = True
except Exception:
    _HAS_RICH = False


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a logger with sensible defaults.

    Configures a root handler once, using Rich if available.
    """
    root_logger = logging.getLogger()

    if not root_logger.handlers:
        if _HAS_RICH:
            logging.basicConfig(
                level=level,
                format="%(message)s",
                datefmt="[%X]",
                handlers=[RichHandler(rich_tracebacks=True, markup=True)],
            )
        else:
            logging.basicConfig(
                level=level,
                format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            )

    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger