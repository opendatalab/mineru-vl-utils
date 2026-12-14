import importlib
from typing import TYPE_CHECKING

from mineru_vl_utils.version import __version__

__lazy_attrs__ = {
    "MinerUClient": (".mineru_client", "MinerUClient"),
    "MinerUSamplingParams": (".mineru_client", "MinerUSamplingParams"),
    "MinerULogitsProcessor": (".logits_processor", "MinerULogitsProcessor"),
}

if TYPE_CHECKING:
    from .logits_processor import MinerULogitsProcessor
    from .mineru_client import MinerUClient, MinerUSamplingParams


def __getattr__(name: str):
    if name in __lazy_attrs__:
        module_name, attr_name = __lazy_attrs__[name]
        module = importlib.import_module(module_name, __name__)
        return getattr(module, attr_name)
    raise AttributeError(f"Module '{__name__}' has no attribute '{name}'")


__all__ = [
    "MinerUClient",
    "MinerUSamplingParams",
    "MinerULogitsProcessor",
    "__version__",
]
