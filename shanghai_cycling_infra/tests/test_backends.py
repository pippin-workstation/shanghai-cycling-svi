"""Real model backends with tiny random weights (skipped when torch is missing)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def test_segformer_backend_with_tiny_random_model(tmp_path):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerImageProcessor

    from svipipe.cv.segment import CITYSCAPES, build_segmenter

    cfg = SegformerConfig(num_labels=19, hidden_sizes=[8, 16, 32, 64], decoder_hidden_size=32,
                          depths=[1, 1, 1, 1], num_attention_heads=[1, 1, 2, 2])
    path = tmp_path / "tiny-segformer"
    SegformerForSemanticSegmentation(cfg).save_pretrained(path)
    SegformerImageProcessor().save_pretrained(path)
    seg = build_segmenter({"backend": "segformer", "model": str(path)}, device="cpu")
    imgs = [np.random.default_rng(k).integers(0, 255, (64, 64, 3), dtype=np.uint8) for k in range(3)]
    masks = seg.predict(imgs)
    assert len(masks) == 3 and masks[0].shape == (64, 64)
    assert masks[0].max() < len(CITYSCAPES)
    wide = seg.predict([np.zeros((32, 64, 3), np.uint8)], size=(32, 64))   # equirectangular input
    assert wide[0].shape == (32, 64)


def test_segformer_rejects_non_cityscapes(tmp_path):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerImageProcessor

    from svipipe.cv.segment import build_segmenter

    cfg = SegformerConfig(num_labels=150, hidden_sizes=[8, 16, 32, 64], decoder_hidden_size=32,
                          depths=[1, 1, 1, 1], num_attention_heads=[1, 1, 2, 2])
    path = tmp_path / "ade"
    SegformerForSemanticSegmentation(cfg).save_pretrained(path)
    SegformerImageProcessor().save_pretrained(path)
    with pytest.raises(ValueError, match="Cityscapes"):
        build_segmenter({"backend": "segformer", "model": str(path)}, device="cpu")
