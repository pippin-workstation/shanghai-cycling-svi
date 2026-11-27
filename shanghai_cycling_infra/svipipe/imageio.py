"""Image reading and writing that is safe for non-ASCII Windows paths.

`cv2.imread` / `cv2.imwrite` fail on paths with Chinese characters on
Windows, so files go through numpy buffers instead. Writes are atomic
(temp file + rename), so an interrupted run never leaves half-written JPEGs.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_bgr(path: str | os.PathLike) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot decode image: {path}")
    return img


def write_jpeg(path: str | os.PathLike, img: np.ndarray, quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise IOError(f"cannot encode JPEG for {path}")
    tmp = path.with_name(path.name + ".tmp")
    buf.tofile(str(tmp))
    os.replace(tmp, path)


def dhash(gray: Image.Image) -> str:
    """64-bit difference hash of a greyscale image, as 16 hex characters."""
    small = np.asarray(gray.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def probe(path: str | os.PathLike, scale: int = 8) -> dict:
    """MD5 of the file, header size and greyscale stats of a 1/`scale` thumbnail.

    JPEG draft mode decodes at reduced scale, so a 4096x2048 panorama costs a
    few milliseconds. Truncated or unreadable files come back with `error`.
    The MD5 finds byte-identical copies, e.g. the same Baidu panorama saved
    under two nearby request coordinates.
    """
    out = {"width": None, "height": None, "fmt": None, "mean": np.nan, "std": np.nan,
           "md5": None, "dhash": None, "error": None}
    try:
        data = Path(path).read_bytes()
        out["md5"] = hashlib.md5(data).hexdigest()
        with Image.open(io.BytesIO(data)) as im:
            out["width"], out["height"] = im.size
            out["fmt"] = im.format
            if im.format == "JPEG":
                im.draft("L", (max(1, im.size[0] // scale), max(1, im.size[1] // scale)))
            gray = im.convert("L")
            arr = np.asarray(gray, dtype=np.float32)
            out["mean"] = float(arr.mean())
            out["std"] = float(arr.std())
            out["dhash"] = dhash(gray)
    except Exception as e:  # corrupt, truncated or not an image
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    return out
