from typing import Any

from loguru import logger


def get_ngram_size(index: int, extra_args: dict[str, Any] | None) -> int:
    """两代 Runner 统一读取请求参数，缺失、非法或非正值均关闭重复抑制。"""
    if not isinstance(extra_args, dict):
        return 0
    try:
        size = max(0, int(extra_args.get("no_repeat_ngram_size", 0)))
    except (TypeError, ValueError, OverflowError):
        size = 0
    if extra_args.get("debug"):
        logger.debug("Request {}: no_repeat_ngram_size = {}", index, size)
    return size
