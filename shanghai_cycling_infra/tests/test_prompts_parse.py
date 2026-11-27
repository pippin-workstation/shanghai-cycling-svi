import json

import pytest

from svipipe.mllm import prompts_epb
from svipipe.mllm.parse import parse_epb

CTX_A = {"semantic_text": "道路占比: 31.0%, 建筑占比: 8.2%, 绿化占比: 10.0%, 天空占比: 34.0%, 人行道占比: 6.7%, 车辆占比: 4.9% [低绿化率] [开放空间]",
         "safety_text": "分隔类型: 绿化带 [最高安全等级]", "poi_text": "周边500米内POI共29个"}
CTX_B = {"semantic_text": "道路占比: 20.0%, 建筑占比: 45.0%, 绿化占比: 5.0%, 天空占比: 20.0%, 人行道占比: 3.0%, 车辆占比: 2.0% [低绿化率] [紧密围合]",
         "safety_text": "分隔类型: 混合 [安全风险较高]", "poi_text": "周边500米内POI共20个"}


def test_image_only_has_no_data_blocks():
    p = prompts_epb.render("safety")
    assert p.startswith("你是一位专业的城市规划师和交通安全专家。请比较两个街景场景的安全性。\n\n**🛡️ 安全性评估重点：**")
    assert "数据参考" not in p and "加权提示" not in p
    assert "1. 为场景A和场景B分别给出安全性评分（1-5分）" in p
    assert p.endswith("- 请提供详细且有洞察力的分析\n")


def test_safety_with_context_matches_java_layout():
    p = prompts_epb.render("safety", CTX_A, CTX_B)
    expected = ("4. 其他安全保障措施\n\n"
                "**语义分割数据参考：**\n"
                f"场景A语义分析：{CTX_A['semantic_text']}\n"
                f"场景B语义分析：{CTX_B['semantic_text']}\n\n"
                "**机非分隔安全数据参考（重要评估依据）：**\n"
                "场景A安全设施：分隔类型: 绿化带 [最高安全等级]\n"
                "场景B安全设施：分隔类型: 混合 [安全风险较高]\n"
                "\n⭐ **机非分隔安全加权提示**：\n"
                "- 绿化带分隔应获得 +1.0分 安全性加权\n"
                "- 护栏分隔应获得 +0.8分 安全性加权\n"
                "- 标线分隔应获得 +0.5分 安全性加权\n\n"
                "**认知记忆处理器要点：**\n")
    assert expected in p
    assert "POI" not in p                      # POI only for accessibility


def test_comfort_tips_follow_semantic_block():
    p = prompts_epb.render("comfort", CTX_A, None)
    assert "**语义分割数据参考（重要评估依据）：**\n场景A语义分析：" in p
    assert "场景B语义分析" not in p           # only images with data get a line
    assert "⭐ **绿化围合度加权提示**：" in p


def test_accessibility_poi_block_is_optional():
    assert "周边设施数据参考" in prompts_epb.render("accessibility", CTX_A, CTX_B)
    no_poi = {k: v for k, v in CTX_A.items() if k != "poi_text"}
    assert "周边设施数据参考" not in prompts_epb.render("accessibility", no_poi, no_poi)


def test_message_order_matches_epb_request_body():
    m = prompts_epb.messages("PROMPT", "data:a", "data:b")[0]["content"]
    assert [c["type"] for c in m] == ["text", "image_url", "text", "image_url", "text"]
    assert m[2]["text"] == "以上是场景A" and m[4]["text"].startswith("以上是场景B。")


def test_unknown_dimension():
    with pytest.raises(ValueError):
        prompts_epb.render("beauty")


GOOD = {"winner": "B", "confidence": 85, "reasoning": "场景B绿化更好，分隔更安全。", "sceneA_analysis": "a",
        "sceneB_analysis": "b", "key_differences": ["x"], "sceneA_score": 3.0, "sceneB_score": 4.5,
        "dimension_analysis": "d"}


def test_parse_valid_and_wrapped():
    j = parse_epb("好的，结果如下：\n```json\n" + json.dumps(GOOD, ensure_ascii=False) + "\n```")
    assert j.valid and j.winner == "B" and j.score_b == 4.5


@pytest.mark.parametrize("change,err", [
    ({"winner": "a"}, "invalid winner"),
    ({"winner": "C"}, "invalid winner"),
    ({"sceneA_score": 6}, "out of range"),
    ({"sceneB_score": None}, "missing scores"),
    ({"reasoning": "短"}, "too short"),
    ({"sceneA_analysis": ""}, "scene analyses"),
])
def test_parse_rejects_like_epb(change, err):
    j = parse_epb(json.dumps({**GOOD, **change}, ensure_ascii=False))
    assert not j.valid and err in j.error


def test_parse_draw_and_garbage():
    assert parse_epb(json.dumps({**GOOD, "winner": "DRAW"}, ensure_ascii=False)).valid
    assert not parse_epb("I cannot compare these images.").valid
