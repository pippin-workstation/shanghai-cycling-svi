"""Motor / non-motor lane separation, the EPB "Safety" context.

EPB classified each sampling point into four classes from a strip of its four
directional views (2048x512, `street_analysis_results.csv`). Backends:

- `ultralytics`: EPB's YOLOv8 weights (classification or detection model);
- `vlm`: zero-shot classification by the MLLM server (no weights needed;
  validate against EPB labels before use);
- `fake`: deterministic stand-in for tests;
- `none`: no separation context.
"""
from __future__ import annotations

import asyncio

import cv2
import numpy as np

EPB_CLASSES = ["mixed_traffic", "segregation_fence", "segregation_green_belt",
               "segregation_paint_line"]
# Words the EPB prompt formatter recognises, with its safety tags.
ZH_LABEL = {"mixed_traffic": "混合", "segregation_fence": "护栏",
            "segregation_green_belt": "绿化带", "segregation_paint_line": "标线"}
SAFETY_TAG = {"绿化带": "[最高安全等级]", "护栏": "[高安全等级]", "标线": "[基础安全等级]",
              "混合": "[安全风险较高]"}
_ALIASES = {
    "mixed_traffic": "mixed_traffic", "mixed": "mixed_traffic", "混合": "mixed_traffic",
    "混合交通": "mixed_traffic",
    "segregation_fence": "segregation_fence", "fence": "segregation_fence", "barrier": "segregation_fence",
    "护栏": "segregation_fence", "护栏分隔": "segregation_fence",
    "segregation_green_belt": "segregation_green_belt", "green_belt": "segregation_green_belt",
    "绿化带": "segregation_green_belt", "绿化带分隔": "segregation_green_belt",
    "segregation_paint_line": "segregation_paint_line", "paint_line": "segregation_paint_line",
    "marking": "segregation_paint_line", "标线": "segregation_paint_line", "分隔标线": "segregation_paint_line",
}


def canonical(label: str) -> str | None:
    return _ALIASES.get(str(label).strip().lower(), _ALIASES.get(str(label).strip()))


def make_strip(views: list[np.ndarray], height: int = 512) -> np.ndarray:
    """Concatenate directional views side by side, each scaled to `height`."""
    out = []
    for v in views:
        if v.shape[0] != height:
            v = cv2.resize(v, (int(round(v.shape[1] * height / v.shape[0])), height),
                           interpolation=cv2.INTER_AREA)
        out.append(v)
    return np.hstack(out)


class FakeSeparator:
    name = "fake"

    def predict(self, strips: list[np.ndarray]) -> list[dict]:
        out = []
        for s in strips:
            k = int(s.mean()) % 4
            probs = np.full(4, 0.1)
            probs[k] = 0.7
            out.append({"label": EPB_CLASSES[k], "probs": dict(zip(EPB_CLASSES, probs.tolist()))})
        return out


class UltralyticsSeparator:
    """EPB YOLOv8 weights. Class names are mapped to the four EPB classes."""

    name = "ultralytics"

    def __init__(self, weights: str, device: str = "cuda", imgsz: int | None = None,
                 class_map: dict | None = None):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.device = device if device.startswith("cuda") else "cpu"
        self.imgsz = imgsz
        names = self.model.names
        self.names = {int(k): (class_map or {}).get(v, canonical(v)) for k, v in names.items()}
        missing = [names[k] for k, v in self.names.items() if v is None]
        if missing:
            raise ValueError(f"cannot map model classes {missing} to {EPB_CLASSES}; "
                             "set cv.separation.class_map")

    def predict(self, strips: list[np.ndarray]) -> list[dict]:
        kw = {"device": self.device, "verbose": False}
        if self.imgsz:
            kw["imgsz"] = self.imgsz
        results = self.model.predict(strips, **kw)
        out = []
        for r in results:
            probs = dict.fromkeys(EPB_CLASSES, 0.0)
            if getattr(r, "probs", None) is not None:          # classification model
                for k, p in enumerate(r.probs.data.float().cpu().numpy().tolist()):
                    probs[self.names[k]] += p
            elif getattr(r, "boxes", None) is not None and len(r.boxes):   # detection model
                for c, conf in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    lab = self.names[int(c)]
                    probs[lab] = max(probs[lab], float(conf))
            if sum(probs.values()) <= 0:
                probs["mixed_traffic"] = 1.0                   # nothing detected: no separation
            total = sum(probs.values())
            probs = {k: v / total for k, v in probs.items()}
            out.append({"label": max(probs, key=probs.get), "probs": probs})
        return out


VLM_PROMPT = (
    "这是同一个街道采样点四个方向的街景拼接图。请判断该路段机动车道与非机动车道之间的分隔方式，"
    "只能从以下四类中选择一类：\n"
    "- segregation_green_belt：绿化带分隔\n- segregation_fence：护栏等硬质隔离\n"
    "- segregation_paint_line：仅有标线分隔\n- mixed_traffic：无分隔，机非混行\n"
    '请只返回JSON：{"separation_type": "<上述英文类名>", "confidence": 0-100}'
)


class VLMSeparator:
    """Zero-shot classification through the MLLM server (validate before use)."""

    name = "vlm"

    def __init__(self, mllm_cfg: dict, concurrency: int = 8):
        self.mllm_cfg = mllm_cfg
        self.concurrency = concurrency

    def predict(self, strips: list[np.ndarray]) -> list[dict]:
        return asyncio.run(self._run(strips))

    async def _run(self, strips):
        from svipipe.mllm.client import MLLMClient, extract_json, image_data_url

        async with MLLMClient.from_config(self.mllm_cfg, concurrency=self.concurrency) as client:
            async def one(strip):
                ok, buf = cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 90])
                msgs = [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url(buf.tobytes())}},
                    {"type": "text", "text": VLM_PROMPT}]}]
                try:
                    res = await client.chat(msgs, max_tokens=60, temperature=0.0)
                    obj = extract_json(res.text) or {}
                    lab = canonical(obj.get("separation_type", ""))
                except Exception:
                    lab, obj = None, {}
                probs = dict.fromkeys(EPB_CLASSES, 0.0)
                if lab:
                    probs[lab] = 1.0
                return {"label": lab, "probs": probs, "confidence": obj.get("confidence")}
            return await asyncio.gather(*[one(s) for s in strips])


def build_separator(sep_cfg: dict, device: str, mllm_cfg: dict, models_dir=None):
    backend = (sep_cfg.get("backend") or "none").lower()
    if backend == "none":
        return None
    if backend == "fake":
        return FakeSeparator()
    if backend == "ultralytics":
        weights = sep_cfg.get("weights")
        if not weights:
            raise ValueError("cv.separation.weights is required for the ultralytics backend")
        from svipipe.config import resolve_path
        return UltralyticsSeparator(str(resolve_path(weights)), device=device,
                                    imgsz=sep_cfg.get("imgsz"), class_map=sep_cfg.get("class_map"))
    if backend == "vlm":
        return VLMSeparator(mllm_cfg, concurrency=int(sep_cfg.get("concurrency", 8)))
    raise ValueError(f"unknown separation backend {backend!r}")
