"""CPU 回放两代 Runner 的注册、请求重排、槽位复用和草稿验证。"""

import sys
from collections.abc import Iterator
from types import SimpleNamespace

import pytest

import mineru_vl_utils

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")


class V1:
    """V1 加载器要求处理器类继承的接口。"""


class V2:
    """V2 加载器独立检查此接口，不能与 V1 共用一个替身。"""


class Buffer:
    """在 CPU 上分离主机写入和每步发布后的状态。"""

    def __init__(self, size: int, dtype: torch.dtype = torch.int32) -> None:
        """建立与请求槽一一对应的两份数据。"""
        self.gpu = torch.zeros(size, dtype=dtype)
        self.np = self.gpu.numpy().copy()

    def copy_to_uva(self) -> None:
        """只在采样器发布写入时更新可见值。"""
        self.gpu.copy_(torch.from_numpy(self.np))


@pytest.fixture
def processor(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[type]:
    """按版本仅提供实际存在的接口，确保公开入口不导入已移除的模块。"""
    minor = request.param
    prefix = "mineru_vl_utils.logits_processor"
    for name in list(sys.modules):
        if name == prefix or name.startswith(prefix + "."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.delattr(mineru_vl_utils, "logits_processor", raising=False)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version_tuple__=(0, minor, 0)))
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(VllmConfig=object))
    if minor < 34:
        v1 = SimpleNamespace(LogitsProcessor=V1, BatchUpdate=object, MoveDirectionality=SimpleNamespace(SWAP="swap"))
        monkeypatch.setitem(sys.modules, "vllm.v1.sample.logits_processor.interface", v1)
    if minor >= 31:
        v2 = SimpleNamespace(LogitsProcessor=V2, LogitsContext=object, LogitsProcRequestState=object)
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.sample.logits_processor.interface", v2)
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.buffer_utils", SimpleNamespace(UvaBackedTensor=Buffer))
    try:
        from mineru_vl_utils import MinerULogitsProcessor

        assert issubclass(MinerULogitsProcessor, V1) == (minor < 34)
        assert issubclass(MinerULogitsProcessor, V2) == (minor >= 31)
        yield MinerULogitsProcessor
    finally:
        for name in list(sys.modules):
            if name == prefix or name.startswith(prefix + "."):
                del sys.modules[name]
        if "logits_processor" in vars(mineru_vl_utils):
            del mineru_vl_utils.logits_processor


def params(size: object) -> SimpleNamespace:
    """复用本地 SamplingParams 和 HTTP vllm_xargs 的传参格式。"""
    return SimpleNamespace(extra_args={"no_repeat_ngram_size": size})


@pytest.mark.parametrize("processor", [19, 30, 31, 32, 33], indirect=True)
def test_v1_live_output_and_swap(processor: type) -> None:
    """V1 以 False 构造时仍走旧路径，交换后跟随原请求的输出列表。"""
    proc = processor(None, torch.device("cpu"), False)
    assert not proc.is_argmax_invariant()
    tokens = [1, 2, 3]
    proc.update_state(SimpleNamespace(removed=[], added=[(0, params(3), [], tokens), (1, params(1), [], [5])], moved=[]))
    scores = proc.apply(torch.zeros(2, 8))
    assert scores[0].eq(0).all() and scores[1, 5].isneginf()
    tokens.append(1)
    proc.update_state(None)
    proc.apply(torch.zeros(2, 8))
    tokens.append(2)
    proc.update_state(SimpleNamespace(removed=[], added=[], moved=[(0, 1, "swap")]))
    assert proc.apply(torch.zeros(2, 8)).isneginf().nonzero().tolist() == [[0, 5], [1, 3]]


@pytest.mark.parametrize("processor", [30, 33], indirect=True)
def test_v1_unigram_blocks_all_output_tokens(processor: type) -> None:
    """单 token 抑制覆盖恢复时已有的输出及后续生成，保留只出现在提示词中的 token。"""
    proc = processor(None, torch.device("cpu"), False)
    tokens = [3, 5]
    proc.update_state(SimpleNamespace(removed=[], added=[(0, params(1), [1, 2], tokens)], moved=[]))
    assert proc.apply(torch.zeros(1, 8)).isneginf().nonzero().tolist() == [[0, 3], [0, 5]]
    tokens.append(6)
    proc.update_state(None)
    assert proc.apply(torch.zeros(1, 8)).isneginf().nonzero().tolist() == [[0, 3], [0, 5], [0, 6]]


def states() -> SimpleNamespace:
    """模拟抢占恢复，prefill 中已经包含输出，未提交区保留旧数据。"""
    prompt = Buffer(3)
    prompt.np[:] = [2, 1, 3]
    prompt.copy_to_uva()
    tokens = torch.tensor([[3, 7, 3, 1, 3, 2, 3, 7], [6, 4, 5, 6, 4, 5, 7, 7], [1, 2, 3, 1, 2, 7, 7, 7]])
    return SimpleNamespace(
        max_num_reqs=3,
        prompt_len=prompt,
        all_token_ids=SimpleNamespace(gpu=tokens),
        total_len=SimpleNamespace(gpu=torch.tensor([7, 6, 5])),
    )


@pytest.mark.parametrize("processor", [31, 32, 33, 34, 35], indirect=True)
def test_v2_reordered_slots_and_reuse(processor: type) -> None:
    """按槽选择不同 n，忽略上界填充、提示词、旧输出和已禁用请求。"""
    proc = processor(None, states())
    ctx = SimpleNamespace(
        idx_mapping_np=np.array([2, 0, 1]),
        expanded_idx_mapping=torch.tensor([2, 0, 1]),
        expanded_local_pos=torch.zeros(3, dtype=torch.int32),
        seq_lens_upper_bound_np=np.array([5, 8, 7, 0]),
    )
    for i, size in enumerate([2, "3", 3]):
        assert proc.add_request(i, params(size))
    proc.apply_staged_writes()
    scores = torch.arange(24).reshape(3, 8).float()
    scores[1, 4] = -torch.inf
    expected = scores.clone()
    expected[1, [1, 2]] = expected[2, 6] = -torch.inf
    assert torch.equal(proc.apply(scores, ctx), expected)
    for size in (0, -1, None, "bad", 2**64):
        assert not proc.add_request(0, params(size))
        proc.apply_staged_writes()
        assert proc.apply(torch.zeros_like(scores), ctx).isneginf().nonzero().tolist() == [[2, 6]]


@pytest.mark.parametrize("processor", [31, 35], indirect=True)
def test_v2_speculative_rows(processor: type) -> None:
    """每行只能看到本请求当前草稿前缀，不能读到其他行或未接受的未来 token。"""
    proc = processor(None, states())
    proc.add_request(2, params(2))
    proc.add_request(1, params(1))
    proc.apply_staged_writes()
    ctx = SimpleNamespace(
        idx_mapping_np=np.array([2, 1]),
        expanded_idx_mapping=torch.tensor([2, 2, 2, 1, 1]),
        expanded_local_pos=torch.tensor([0, 1, 2, 0, 1]),
        input_ids=torch.tensor([2, 1, 2, 5, 3]),
        seq_lens_upper_bound_np=np.array([7, 7]),
    )
    assert proc.apply(torch.zeros(5, 8), ctx).isneginf().nonzero().tolist() == [
        [1, 2],
        [2, 1],
        [3, 4],
        [3, 5],
        [3, 6],
        [4, 3],
        [4, 4],
        [4, 5],
        [4, 6],
    ]


@pytest.mark.parametrize("processor", [35], indirect=True)
def test_v2_default_size_and_short_output(processor: type) -> None:
    """默认 100 元组在第 100 个输出才可能命中，禁用行无效的候选不能参与屏蔽。"""
    state = states()
    state.all_token_ids.gpu = torch.full((3, 128), 999, dtype=torch.int32)
    state.all_token_ids.gpu[0, 2:102] = 3
    state.total_len.gpu[0] = 101
    proc = processor(None, state)
    proc.add_request(0, params(100))
    proc.add_request(1, params(None))
    proc.apply_staged_writes()
    ctx = SimpleNamespace(
        idx_mapping_np=np.array([1, 0]),
        expanded_idx_mapping=torch.tensor([1, 0]),
        expanded_local_pos=torch.zeros(2, dtype=torch.int32),
        seq_lens_upper_bound_np=np.array([6, 102]),
    )
    assert proc.apply(torch.zeros(2, 8), ctx).eq(0).all()
    state.total_len.gpu[0] += 1
    assert proc.apply(torch.zeros(2, 8), ctx).isneginf().nonzero().tolist() == [[1, 3]]
