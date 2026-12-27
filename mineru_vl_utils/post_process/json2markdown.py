import re

from loguru import logger


def json2md(json_data: dict) -> str:
    content_list = []
    last_text_contd_idx = -1
    for idx, bbox_info in enumerate(json_data):
        try:
            ctype = bbox_info.get("type", "text")
            content = bbox_info["content"]
            if content is not None and not isinstance(content, str):
                logger.warning("Skipping bbox {} with non-string content of type {}", idx, type(content).__name__)
                continue
            if content:
                if bbox_info.get("merge_prev", False) and last_text_contd_idx >= 0:
                    previous = content_list[last_text_contd_idx]
                    # 只看拼接处，后文中的汉字不影响英文单词间的空格。
                    if not previous[-1].isspace() and not re.match(r"[\s\u4e00-\u9fff\u3400-\u4dbf]", content):
                        content = " " + content
                    content_list[last_text_contd_idx] += content
                else:
                    content_list.append(content)
                    if ctype == "text":
                        last_text_contd_idx = len(content_list) - 1
        except Exception as e:
            logger.warning("Failed to process bbox {}: {}; bbox_info: {}", idx, e, bbox_info)
            continue
    md_result = "\n\n".join(content_list)
    return md_result
