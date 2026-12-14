"""Model Runner V2 的输出 n-gram 重复抑制。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsContext, LogitsProcessor, LogitsProcRequestState

from .ngram import get_ngram_size

if TYPE_CHECKING:
    import torch
    from vllm import SamplingParams
    from vllm.config import VllmConfig


class VllmV2NoRepeatNGramLogitsProcessor(LogitsProcessor):
    """按稳定请求槽记录 n，历史 token 始终来自 Runner，避免抢占恢复后缓存失效。"""

    def __init__(self, vllm_config: VllmConfig, req_states: LogitsProcRequestState) -> None:
        """只在 worker 中创建参数缓冲区，前端校验处理器时不初始化设备。"""
        import torch
        from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

        self.req_states = req_states
        self.sizes = UvaBackedTensor(req_states.max_num_reqs, dtype=torch.int32)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        """槽位重用时也必须覆盖关闭状态，超过上下文容量的 n 不可能命中。"""
        size = get_ngram_size(req_idx, sampling_params.extra_args)
        if size > self.req_states.all_token_ids.gpu.shape[1]:
            size = 0
        self.sizes.np[req_idx] = size
        return size > 0

    def apply_staged_writes(self) -> None:
        """按 V2 采样器的写入时序发布新请求参数。"""
        self.sizes.copy_to_uva()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        """用主机长度上界限定窗口，按设备上的真实长度和每行草稿位置屏蔽重复 token。"""
        import numpy as np

        slots = ctx.idx_mapping_np
        sizes = self.sizes.np[slots]
        bounds = ctx.seq_lens_upper_bound_np[: len(slots)] - self.req_states.prompt_len.np[slots]
        active = (sizes > 0) & (sizes <= bounds)
        if not active.any():
            return logits

        width = int(bounds[active].max())
        rows = ctx.expanded_idx_mapping.long()
        history = self._output_history(ctx, rows, width)
        row_sizes = self.sizes.gpu[rows]
        for size in np.unique(sizes[active]):
            _mask_repeats(logits, history, row_sizes == int(size), int(size))
        return logits

    def _output_history(self, ctx: LogitsContext, rows: torch.Tensor, width: int) -> torch.Tensor:
        """右对齐每行已生成的 token，排除提示词，只拼入该行之前已知的草稿。"""
        import torch

        states = self.req_states
        tokens = states.all_token_ids.gpu
        offsets = torch.arange(-width, 0, device=rows.device)
        local = ctx.expanded_local_pos[:, None]
        positions = states.total_len.gpu[rows, None] + local + offsets
        history = tokens[rows[:, None], positions.clamp(0, tokens.shape[1] - 1)]
        if len(rows) > len(ctx.idx_mapping_np):
            # 每个请求的第 0 行输入是最后一个已提交 token，草稿从第 1 行开始。
            draft_rows = torch.arange(len(rows), device=rows.device)[:, None] + offsets + 1
            history = torch.where(local + offsets >= 0, ctx.input_ids[draft_rows.clamp_min(0)], history)
        return history.masked_fill(positions < states.prompt_len.gpu[rows, None], -1)


def _mask_repeats(logits: torch.Tensor, history: torch.Tensor, enabled: torch.Tensor, size: int) -> None:
    """匹配历史窗口与当前后缀，重复命中的候选取最小值，保留其余采样约束。"""
    import torch

    windows = history.unfold(1, size, 1)
    matches = (windows[:, :, 0] >= 0) & enabled[:, None]
    # unfold 本身是视图，分块限制长序列比较时的布尔临时张量大小。
    chunk = max(1, (16 * 1024 * 1024) // matches.numel())
    suffix = history[:, None, history.shape[1] - size + 1 :]
    for start in range(0, size - 1, chunk):
        end = min(size - 1, start + chunk)
        matches &= (windows[:, :, start:end] == suffix[:, :, start:end]).all(dim=-1)

    candidates = windows[:, :, -1].long()
    # 同批未启用的行以及草稿填充值也会参与 scatter，不能将无效 id 用作下标。
    matches &= (candidates >= 0) & (candidates < logits.shape[1])
    penalties = torch.full_like(candidates, float("inf"), dtype=logits.dtype)
    penalties.masked_fill_(matches, -float("inf"))
    logits.scatter_reduce_(1, candidates.clamp(0, logits.shape[1] - 1), penalties, reduce="amin")
