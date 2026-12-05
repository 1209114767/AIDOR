"""日志初始化。"""
from __future__ import annotations

import logging
import sys

from app.config import LOGS_DIR


def setup_logging() -> logging.Logger:
    log_file = LOGS_DIR / "application.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    logger = logging.getLogger("aidor")
    logger.info("AIDOR Web 服务启动")
    return logger
