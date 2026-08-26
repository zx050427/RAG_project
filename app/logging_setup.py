"""loguru 日志初始化:控制台彩色输出 + 按天滚动文件。

InterceptHandler 把标准库 logging(uvicorn / chromadb / httpx)的日志
统一转发到 loguru,保证全应用只有一套日志格式。
"""
import logging
import sys
from pathlib import Path

from loguru import logger


class InterceptHandler(logging.Handler):
    """把标准库 logging 记录转发到 loguru。"""

    def emit(self, record: logging.LogRecord) -> None:
        logger.opt(depth=6, exception=record.exc_info).log(
            record.levelname, record.getMessage()
        )


def setup_logging(log_dir: Path, level: str = "INFO") -> None:
    """初始化 loguru(可重复调用,幂等)。

    :param log_dir: 日志文件目录
    :param level: 日志级别
    """
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        colorize=True,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
    )

    log_dir.mkdir(parents=True, exist_ok=True)
    # encoding="utf-8" 必须显式指定,否则 Windows 下中文日志写文件会报 GBK 编码错误
    logger.add(
        str(log_dir / "app_{time:YYYY-MM-DD}.log"),
        rotation="10 MB",
        retention="7 days",
        encoding="utf-8",
        enqueue=True,
        backtrace=True,
        diagnose=False,
        level=level,
    )

    # 接管标准库日志
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    for _name in ("uvicorn", "uvicorn.access", "uvicorn.error", "chromadb", "httpx"):
        logging.getLogger(_name).handlers = [InterceptHandler()]
