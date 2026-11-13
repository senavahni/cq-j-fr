"""
Modul konfigurasi logging terpusat untuk seluruh aplikasi.

Gunakan `get_logger(__name__)` di setiap modul untuk mendapatkan logger
yang sudah terkonfigurasi. Log akan ditulis ke console sekaligus ke file
`.log` yang disimpan di folder `logs/` pada root project (di luar folder
`services/`), sehingga tidak tercampur dengan source code.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Root project = satu level di atas folder "services" (tempat file ini berada).
BASE_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "app.log"

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str = "app", level: int = logging.INFO) -> logging.Logger:
    """
    Membuat (atau mengambil) logger dengan konfigurasi standar aplikasi.

    Args:
        name: Nama logger, biasanya diisi dengan `__name__` modul pemanggil.
        level: Level minimum log yang akan dicatat (default: INFO).

    Returns:
        Instance `logging.Logger` yang sudah memiliki console handler
        dan file handler (ditulis ke `logs/app.log` di root project).
    """
    logger = logging.getLogger(name)

    # Hindari penambahan handler berulang jika logger sudah pernah dibuat.
    if logger.handlers:
        return logger

    logger.setLevel(level)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,  # 5 MB per file
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.propagate = False

    return logger
