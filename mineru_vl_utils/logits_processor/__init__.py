"""按 vLLM 正式版提供的 Runner 接口选择重复抑制器。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm import __version_tuple__

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsContext, LogitsProcRequestState

if __version_tuple__[:2] < (0, 31):
    from .vllm_v1_no_repeat_ngram import VllmV1NoRepeatNGramLogitsProcessor as MinerULogitsProcessor
elif __version_tuple__[:2] >= (0, 34):
    from .vllm_v2_no_repeat_ngram import VllmV2NoRepeatNGramLogitsProcessor as MinerULogitsProcessor
else:
    from .vllm_v1_no_repeat_ngram import VllmV1NoRepeatNGramLogitsProcessor
    from .vllm_v2_no_repeat_ngram import VllmV2NoRepeatNGramLogitsProcessor

    class MinerULogitsProcessor(VllmV1NoRepeatNGramLogitsProcessor, VllmV2NoRepeatNGramLogitsProcessor):
        """0.31–0.33 的两种加载器都先校验子类，再按实际 Runner 的协议构造实例。"""

        def __init__(
            self,
            vllm_config: VllmConfig,
            device_or_states: torch.device | LogitsProcRequestState,
            is_pin_memory: bool | None = None,
        ) -> None:
            """V1 传入设备和布尔值（可能为 False），V2 只传请求状态。"""
            if is_pin_memory is None:
                VllmV2NoRepeatNGramLogitsProcessor.__init__(self, vllm_config, device_or_states)
            else:
                VllmV1NoRepeatNGramLogitsProcessor.__init__(self, vllm_config, device_or_states, is_pin_memory)

        def apply(self, logits: torch.Tensor, ctx: LogitsContext | None = None) -> torch.Tensor:
            """V2 每步传入批次映射，V1 使用 update_state 维护的请求列表。"""
            if ctx is None:
                return VllmV1NoRepeatNGramLogitsProcessor.apply(self, logits)
            return VllmV2NoRepeatNGramLogitsProcessor.apply(self, logits, ctx)


__all__ = ["MinerULogitsProcessor"]
