"""Small logging helpers shared by the model and CLI."""

import logging
import os


def get_logger(name=__name__, level=logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if int(os.environ.get("RANK", 0)) != 0:
        logger.disabled = True
    return logger


def setup_logging(log_level=logging.INFO, is_main_process=None, **kwargs):
    main = (
        int(os.environ.get("RANK", 0)) == 0
        if is_main_process is None
        else is_main_process
    )
    logging.basicConfig(
        level=log_level if main else logging.ERROR,
        format="%(asctime)s %(levelname)s %(message)s",
    )
