import pytest

from mineru_vl_utils.post_process import json2md
from mineru_vl_utils.structs import ContentBlock


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("The", "model supports 中文", "The model supports 中文"),
        ("The", "model", "The model"),
        ("The ", "model", "The model"),
        ("The", " model", "The model"),
        ("The\n", "model", "The\nmodel"),
        ("文档", "识别", "文档识别"),
        ("支持", "中文 and English", "支持中文 and English"),
    ],
)
def test_merge_prev_spacing(left, right, expected):
    blocks = [
        ContentBlock("text", [0, 0, 1, 0.5], content=left),
        ContentBlock("text", [0, 0.5, 1, 1], content=right, merge_prev=True),
    ]
    assert json2md(blocks) == expected


@pytest.mark.parametrize("invalid", [1, True, ["text"], {"text": "invalid"}])
def test_bad_block_does_not_break_join_or_replace_last_text(invalid):
    blocks = [
        {"type": "text", "content": "First"},
        {"type": "text", "content": invalid},
        {"type": "text", "content": "line", "merge_prev": True},
        {"type": "text", "content": "Second"},
    ]
    assert json2md(blocks) == "First line\n\nSecond"


def test_merge_prev_uses_last_text_across_other_blocks():
    blocks = [
        {"type": "text", "content": "The"},
        {"type": "image", "content": "![figure](a.png)"},
        {"type": "text", "content": "model", "merge_prev": True},
        {"type": "text", "content": "works with 中文", "merge_prev": True},
        {"type": "text", "content": "Next paragraph"},
    ]
    assert json2md(blocks) == "The model works with 中文\n\n![figure](a.png)\n\nNext paragraph"
