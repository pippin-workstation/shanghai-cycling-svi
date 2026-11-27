"""EPB prompts, ported verbatim from the EPB Java code.

Source: ycy/elo-rating-app-3dimensions (copy in epb_original/code/):
- PromptEngineService.generate*Prompt: dimension prompts with optional
  semantic and separation blocks (only added when context exists);
- QwenVLApiService.buildEnhancedPrompt: JSON answer instructions;
- QwenVLApiService.buildRequestBody: content order text, image A, "以上是场景A",
  image B, closing instruction.

Not in the EPB code: the POI block (`poi_lines`) reconstructs the EPB paper's
500 m POI context for Accessibility; it is only added when POI context is on.
"""
from __future__ import annotations

from dataclasses import dataclass

DIMENSIONS = ("feasibility", "accessibility", "safety", "comfort", "pleasantness")
NAME_ZH = {"feasibility": "可骑行性", "accessibility": "可达性", "safety": "安全性",
           "comfort": "舒适性", "pleasantness": "愉悦性"}


@dataclass(frozen=True)
class _Dim:
    head: str
    focus: str
    semantic_label: str
    semantic_tips: str        # appended after the semantic lines ("\n" when none)
    safety_label: str
    safety_tips: str          # appended after the separation lines ("\n" when none)
    memory: str


_SEM = "**语义分割数据参考：**\n"
_SEM_KEY = "**语义分割数据参考（重要评估依据）：**\n"
_SAF = "**机非分隔安全数据参考：**\n"
_SAF_KEY = "**机非分隔安全数据参考（重要评估依据）：**\n"

_DIMS = {
    "feasibility": _Dim(
        head="你是一位专业的城市规划师和交通工程专家。请比较两个街景场景的可骑行性。\n\n",
        focus=("**🚲 可骑行性评估重点：**\n"
               "评估自行车道连续性，是否有连续的非机动车道等。\n"
               "重点关注：\n"
               "1. 自行车道的连续性\n"
               "2. 非机动车道的完整程度\n"
               "3. 自行车通行路径的连贯性\n\n"),
        semantic_label=_SEM, semantic_tips="\n", safety_label=_SAF, safety_tips="\n",
        memory=("**认知记忆处理器要点：**\n"
                "- 结合空间记忆中的地形认知和导航便利性\n"
                "- 利用环境记忆中的物理可行性评估\n"
                "- 考虑认知地图中的路径选择偏好\n\n"),
    ),
    "accessibility": _Dim(
        head="你是一位专业的城市规划师和可达性专家。请比较两个街景场景的可达性。\n\n",
        focus=("**🎯 可达性评估重点：**\n"
               "评估可到达目的地丰富程度，商店、公共服务设施等。\n"
               "重点关注：\n"
               "1. 可到达目的地的丰富程度\n"
               "2. 周边商店、商业设施的数量和种类\n"
               "3. 公共服务设施（学校、医院、政府机构等）的可达性\n\n"),
        semantic_label=_SEM, semantic_tips="\n", safety_label=_SAF, safety_tips="\n",
        memory=("**认知记忆处理器要点：**\n"
                "- 结合目的地记忆中的功能多样性和可达性评估\n"
                "- 利用空间记忆中的位置记忆强度和导航相关性\n"
                "- 考虑认知网络中的空间-目的地连接强度\n\n"),
    ),
    "safety": _Dim(
        head="你是一位专业的城市规划师和交通安全专家。请比较两个街景场景的安全性。\n\n",
        focus=("**🛡️ 安全性评估重点：**\n"
               "评估机非车道分隔类型，护栏、绿化带等安全设施。\n"
               "重点关注：\n"
               "1. 机非车道分隔类型和质量\n"
               "2. 护栏等物理分隔设施\n"
               "3. 绿化带等安全设施\n"
               "4. 其他安全保障措施\n\n"),
        semantic_label=_SEM, semantic_tips="\n", safety_label=_SAF_KEY,
        safety_tips=("\n⭐ **机非分隔安全加权提示**：\n"
                     "- 绿化带分隔应获得 +1.0分 安全性加权\n"
                     "- 护栏分隔应获得 +0.8分 安全性加权\n"
                     "- 标线分隔应获得 +0.5分 安全性加权\n\n"),
        memory=("**认知记忆处理器要点：**\n"
                "- 结合环境记忆中的安全感知和分隔安全性评估\n"
                "- 利用空间记忆中的风险认知和安全地标识别\n"
                "- 考虑认知网络中的安全-舒适度关联强度\n\n"),
    ),
    "comfort": _Dim(
        head="你是一位专业的城市规划师和环境设计专家。请比较两个街景场景的舒适性。\n\n",
        focus=("**😌 舒适性评估重点：**\n"
               "评估建筑围合度的适宜程度，建筑围合度适度，提高骑行舒适性。\n"
               "重点关注：\n"
               "1. 建筑围合度的适宜程度\n"
               "2. 建筑围合对骑行舒适性的影响\n"
               "3. 空间尺度的适宜性\n\n"),
        semantic_label=_SEM_KEY,
        semantic_tips=("\n⭐ **绿化围合度加权提示**：\n"
                       "- 高绿化覆盖率(>30%)在舒适性维度应获得 +0.5-1.0分 加权\n"
                       "- 自然环境复合效应：高绿化+低建筑密度+开阔天空的组合应获得双重加分\n\n"),
        safety_label=_SAF, safety_tips="\n",
        memory=("**认知记忆处理器要点：**\n"
                "- 结合环境记忆中的舒适度记忆和绿化愉悦感评估\n"
                "- 利用空间记忆中的空间围合感和心理效应分析\n"
                "- 考虑认知网络中的自然-舒适度情感共鸣\n\n"),
    ),
    "pleasantness": _Dim(
        head="你是一位专业的城市规划师和景观美学专家。请比较两个街景场景的愉悦性。\n\n",
        focus=("**🌳 愉悦性评估重点：**\n"
               "评估街边绿化丰富程度，树荫、草坪、行道树等。\n"
               "重点关注：\n"
               "1. 街边绿化的丰富程度\n"
               "2. 树荫覆盖情况\n"
               "3. 草坪、绿地的分布\n"
               "4. 行道树等绿化设施\n\n"),
        semantic_label=_SEM_KEY,
        semantic_tips=("\n⭐ **绿化愉悦度加权提示**：\n"
                       "- 高绿化覆盖率(>30%)在愉悦性维度应获得显著加分(+0.5-1.0分)\n"
                       "- 自然环境复合效应：高绿化+低建筑密度+开阔天空的组合应在愉悦性上获得双重加分\n\n"),
        safety_label=_SAF, safety_tips="\n",
        memory=("**认知记忆处理器要点：**\n"
                "- 结合环境记忆中的绿化愉悦感和心理恢复性评估\n"
                "- 利用空间记忆中的情感倾向和美学地标识别\n"
                "- 考虑认知网络中的情感共鸣度和记忆强度\n\n"),
    ),
}

JSON_SUFFIX = (
    "\n\n请严格按照以下JSON格式返回分析结果：\n"
    "{\n"
    "  \"winner\": \"A或B\",\n"
    "  \"confidence\": 85,\n"
    "  \"reasoning\": \"详细的评估理由和分析\",\n"
    "  \"sceneA_analysis\": \"场景A的特征分析\",\n"
    "  \"sceneB_analysis\": \"场景B的特征分析\",\n"
    "  \"key_differences\": [\"差异点1\", \"差异点2\", \"差异点3\"],\n"
    "  \"sceneA_score\": 4.0,\n"
    "  \"sceneB_score\": 3.5,\n"
    "  \"dimension_analysis\": \"针对当前评估维度的专业分析\"\n"
    "}\n\n"
    "注意：\n"
    "- winner必须是\"A\"或\"B\"\n"
    "- confidence是0-100的数值\n"
    "- sceneA_score和sceneB_score是1.0-5.0的评分\n"
    "- 请提供详细且有洞察力的分析\n"
)
AFTER_A = "以上是场景A"
AFTER_B = "以上是场景B。请基于这两个场景进行详细对比分析，并严格按照JSON格式返回结果。"


def _block(label: str, line_a: str | None, line_b: str | None, prefix: str, tips: str) -> str:
    if line_a is None and line_b is None:
        return ""
    s = label
    if line_a is not None:
        s += f"场景A{prefix}：{line_a}\n"
    if line_b is not None:
        s += f"场景B{prefix}：{line_b}\n"
    return s + tips


def render(dimension: str, ctx_a: dict | None = None, ctx_b: dict | None = None) -> str:
    """Full text prompt (dimension prompt + JSON instructions).

    ctx_a / ctx_b: dicts with optional `semantic_text`, `safety_text`,
    `poi_text`; None (image-only version) leaves out every data block.
    """
    if dimension not in _DIMS:
        raise ValueError(f"unknown dimension {dimension!r}; expected one of {DIMENSIONS}")
    d = _DIMS[dimension]
    a, b = ctx_a or {}, ctx_b or {}
    p = d.head + d.focus
    p += _block(d.semantic_label, a.get("semantic_text"), b.get("semantic_text"), "语义分析",
                d.semantic_tips)
    p += _block(d.safety_label, a.get("safety_text"), b.get("safety_text"), "安全设施", d.safety_tips)
    if dimension == "accessibility":  # reconstruction of the EPB paper's POI context
        p += _block("**周边设施数据参考（POI）：**\n", a.get("poi_text"), b.get("poi_text"), "周边设施", "\n")
    name = NAME_ZH[dimension]
    p += d.memory
    p += ("请基于以上专业知识和数据，客观分析两个场景：\n"
          f"1. 为场景A和场景B分别给出{name}评分（1-5分）\n"
          f"2. 选择{name}更高的场景作为获胜者\n"
          "3. 提供详细的专业分析和评分理由\n"
          "\n注意：评分标准为1分（很差）、2分（较差）、3分（一般）、4分（良好）、5分（优秀）")
    return p + JSON_SUFFIX


def messages(prompt: str, url_a: str, url_b: str) -> list[dict]:
    """OpenAI-style chat messages in the EPB content order."""
    return [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": url_a}},
        {"type": "text", "text": AFTER_A},
        {"type": "image_url", "image_url": {"url": url_b}},
        {"type": "text", "text": AFTER_B},
    ]}]
