"""Кодирование готового кадра (этап 1 «фото на боевой», 30 ноя): PNG или WebP.

PNG — как SaveImage ядра (`compress_level=4`, без метаданных: воркер запущен с
`--disable-metadata`). WebP — качество, «без потерь», `method` (0 — быстрее, 6 — меньше файл);
что идёт в боевую — решает Глеб по сравнению в этапе 2. Без импортов ComfyUI.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

FORMATS = ("png", "webp")


def encode(pixels: np.ndarray, fmt: str, quality: int = 90, lossless: bool = False, method: int = 4) -> tuple[bytes, str]:
    """`pixels` — H×W×3 (или ×4) float 0..1, как кадр ComfyUI. → (байты, расширение)."""
    if fmt not in FORMATS:
        raise ValueError(f"NastiaSaveImage: формат — {', '.join(FORMATS)}")
    image = Image.fromarray(np.clip(255.0 * pixels, 0, 255).astype(np.uint8))
    out = io.BytesIO()
    if fmt == "png":
        image.save(out, format="PNG", compress_level=4)
    else:
        image.save(out, format="WEBP", quality=int(quality), lossless=bool(lossless), method=int(method))
    return out.getvalue(), fmt
