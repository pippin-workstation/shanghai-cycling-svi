"""Semantic segmentation (Cityscapes classes) and the EPB street metrics.

EPB used DeepLabV3+ trained on Cityscapes; its weights are not in the EPB
materials, so the default backend is SegFormer trained on Cityscapes (same 19
classes, loaded through Hugging Face `transformers`). Another Cityscapes
model can be plugged in by adding a backend with the same `predict` method.

Metrics per image (shares of all pixels):
- GVI = vegetation; SVF = sky (EPB's "lsl" and sky columns);
- enclosure = (building + wall + fence + vegetation) / (road + sidewalk).
  EPB does not define its "enclosure ratio" (Fig S2 quotes 2.32 and 1.41);
  this vertical-to-horizontal ratio is a reconstruction of that measure;
- openness = 2 * sky - building (EPB Java `calculateSpatialOpenness`).
"""
from __future__ import annotations

import numpy as np

CITYSCAPES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic_light",
              "traffic_sign", "vegetation", "terrain", "sky", "person", "rider", "car", "truck",
              "bus", "train", "motorcycle", "bicycle"]
IDX = {name: i for i, name in enumerate(CITYSCAPES)}


def class_shares(mask: np.ndarray) -> np.ndarray:
    counts = np.bincount(mask.ravel().astype(np.int64), minlength=len(CITYSCAPES))[:len(CITYSCAPES)]
    return counts / max(mask.size, 1)


def metrics(shares: np.ndarray) -> dict:
    s = {name: float(shares[i]) for i, name in enumerate(CITYSCAPES)}
    vertical = s["building"] + s["wall"] + s["fence"] + s["vegetation"]
    horizontal = s["road"] + s["sidewalk"]
    return {
        "gvi": s["vegetation"],
        "svf": s["sky"],
        "enclosure": vertical / horizontal if horizontal > 1e-6 else np.nan,
        "openness": 2.0 * s["sky"] - s["building"],
    }


class FakeSegmenter:
    """Deterministic stand-in for tests: sky / building+vegetation / road bands,
    proportions shifted by image brightness so different images differ."""

    name = "fake"

    def predict(self, images: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for img in images:
            h, w = img.shape[:2]
            b = float(img.mean()) / 255.0
            m = np.full((h, w), IDX["road"], np.uint8)
            sky_end = int(h * (0.2 + 0.2 * b))
            mid_end = int(h * 0.6)
            m[:sky_end] = IDX["sky"]
            m[sky_end:mid_end, : w // 2] = IDX["building"]
            m[sky_end:mid_end, w // 2:] = IDX["vegetation"]
            m[mid_end:, : w // 8] = IDX["sidewalk"]
            out.append(m)
        return out


class SegformerSegmenter:
    """Hugging Face SegFormer fine-tuned on Cityscapes (19 classes)."""

    name = "segformer"

    def __init__(self, model: str, device: str = "cuda", fp16: bool = True):
        import torch
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("cv.device is cuda but torch sees no GPU; install the CUDA build "
                               "of PyTorch or set cv.device=cpu")
        self.torch = torch
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model)
        net = SegformerForSemanticSegmentation.from_pretrained(model)
        if net.config.num_labels != len(CITYSCAPES):
            raise ValueError(f"{model} has {net.config.num_labels} classes; a Cityscapes model "
                             "(19 classes) is required")
        self.dtype = torch.float16 if (fp16 and device.startswith("cuda")) else torch.float32
        self.net = net.to(device=device, dtype=self.dtype).eval()

    def predict(self, images: list[np.ndarray], size: tuple[int, int] | None = None) -> list[np.ndarray]:
        import cv2
        torch = self.torch
        h, w = images[0].shape[:2]
        th, tw = size or (h, w)
        rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images]
        inputs = self.processor(images=rgb, return_tensors="pt", size={"height": th, "width": tw})
        with torch.inference_mode():
            logits = self.net(pixel_values=inputs["pixel_values"].to(self.device, self.dtype)).logits
            logits = torch.nn.functional.interpolate(logits.float(), size=(h, w), mode="bilinear",
                                                     align_corners=False)
            return list(logits.argmax(1).to(torch.uint8).cpu().numpy())


def build_segmenter(seg_cfg: dict, device: str = "cuda", models_dir=None):
    backend = (seg_cfg.get("backend") or "segformer").lower()
    if backend == "fake":
        return FakeSegmenter()
    if backend == "segformer":
        model = str(seg_cfg.get("model") or "nvidia/segformer-b5-finetuned-cityscapes-1024-1024")
        if models_dir is not None and (models_dir / model).exists():
            model = str(models_dir / model)  # local copy under paths.models_dir
        return SegformerSegmenter(model, device=device, fp16=bool(seg_cfg.get("fp16", True)))
    raise ValueError(f"unknown segmentation backend {backend!r}")
