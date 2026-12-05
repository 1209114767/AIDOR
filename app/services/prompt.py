"""VLM 提示词生成。"""
from __future__ import annotations

import logging

logger = logging.getLogger("aidor.prompt")


def generate_api_prompt(
    categories: list[str],
    scaled_width: int,
    scaled_height: int,
    custom_prompt: str = "",
) -> str:
    categories_text = ", ".join(categories) if categories else "物体"
    category_features = ""
    for cat in categories:
        if cat == "object":
            category_features += (
                f"- {cat}：全身覆盖式服装，含帽子/连体设计，重点识别外轮廓，"
                f"包括银色、白色、蓝色、黄色等各种颜色\n"
                f"- 特别注意：工业环境中的银色object、隔热服、防化服等特殊object\n"
            )
        elif cat == "扫把":
            category_features += f"- {cat}：长杆状清洁工具，含杆部和刷头\n"
        elif cat == "安全帽":
            category_features += f"- {cat}：头部圆形/半球形佩戴物\n"
        else:
            category_features += f"- {cat}：识别物体完整外轮廓\n"

    base_prompt = f"""# 角色
你是一个专业的安全检查员，专门负责识别工作场所中的个人防护装备。

# 任务
仔细分析提供的图像，检测其中是否存在{categories_text}。如果存在，请返回精确的边界框坐标。

# 目标特征
{category_features}

# 坐标系统
- 图像左上角为原点(0,0)
- x轴向右延伸，y轴向下延伸
- 边界框格式：[x1, y1, x2, y2]，其中(x1,y1)是左上角坐标，(x2,y2)是右下角坐标
- 坐标范围：0 ≤ x1 < x2 ≤ {scaled_width}，0 ≤ y1 < y2 ≤ {scaled_height}
- 若你内部按原图分辨率估框，请仍换算到上述送检图宽高后再输出 JSON

# 输出要求
1. 仅返回JSON格式，不添加任何解释文字
2. 如果检测到{categories_text}，返回包含边界框的JSON
3. 如果未检测到{categories_text}，返回空数组
4. 确保JSON格式正确，无语法错误

# 输出格式示例
如果你检测到目标：
{{
  "objects": [
    {{
      "label": "{categories_text}",
      "confidence": 0.95,
      "bbox": [100, 150, 600, 700]
    }}
  ]
}}

如果未检测到目标：
{{
  "objects": []
}}

请严格按照上述格式返回结果，只返回JSON，不添加任何其他内容。"""

    if (custom_prompt or "").strip():
        return f"{base_prompt}\n\n补充要求：{(custom_prompt or '').strip()}"
    return base_prompt
