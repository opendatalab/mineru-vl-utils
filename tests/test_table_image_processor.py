"""外部版面中的印章是叠加图层，只有普通插图参与表内遮盖和回填。"""

import asyncio
from io import BytesIO
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image, ImageDraw

from mineru_vl_utils import MinerUClient
from mineru_vl_utils.post_process import table_image_processor


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("image_analysis", [False, True])
@pytest.mark.parametrize(("angle", "top"), [(0, 0.2), (90, 0.2), (0, 0.7)])
def test_external_table_keeps_seal_and_embeds_only_illustration(
    monkeypatch: pytest.MonkeyPatch, use_async: bool, image_analysis: bool, angle: int, top: float
) -> None:
    """用实际模型输入像素检查表内、压边和旋转场景，同时验证独立图片分析仍服从开关。"""
    client = MinerUClient(
        backend="http-client", server_url="http://test", model_name="test", skip_model_name_checking=True, use_tqdm=False
    )
    image = Image.new("RGB", (200, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.line((0, round(top * 200) + 10, 98, round(top * 200) + 10), fill="black", width=3)
    draw.ellipse((21, round(top * 200) + 1, 78, round(top * 200) + 47), outline="red", width=3)
    draw.rectangle((120, 40, 179, 99), fill="blue")
    seal = {"type": "image", "sub_type": "seal", "bbox": [0.1, top, 0.4, top + 0.25]}
    blocks = [
        {"type": "table", "bbox": [0, 0, 1, 0.8], "angle": angle},
        seal,
        {"type": "image", "bbox": [0.6, 0.2, 0.9, 0.5]},
    ]
    uid = Mock(side_effect=["ACD2", "HTK3"])
    monkeypatch.setattr(table_image_processor, "_generate_uid", uid)
    answers = ["<fcel>[ACD2]<nl>"] + ([""] if image_analysis else [])
    predict = (AsyncMock if use_async else Mock)(return_value=answers)
    monkeypatch.setattr(client.client, "aio_batch_predict" if use_async else "batch_predict", predict)
    try:
        method = client.aio_batch_extract_with_layout if use_async else client.batch_extract_with_layout
        result = method([image], [blocks], image_analysis=image_analysis)
        if use_async:
            result = asyncio.run(result)
        assert uid.call_count == 1
        images, prompts = predict.call_args.args[:2]
        assert len(prompts) == 1 + int(image_analysis)
        with Image.open(BytesIO(images[0])) as crop:
            upright = crop.rotate(-angle, expand=True)
            assert upright.crop((0, 0, 100, 160)).tobytes() == image.crop((0, 0, 100, 160)).tobytes()
        table, detached = result[0]
        assert table.content.count('<img src="data:image/jpeg;base64,') == 1
        assert detached["sub_type"] == "seal" and detached.bbox == seal["bbox"]
    finally:
        image.close()
        asyncio.run(client.aclose())
