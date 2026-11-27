"""Наши узлы ComfyUI для воркера Krea 2 (флагманы, этап 4, 27 ноя).

`NastiaLoraFromUrl` — LoRA флагмана из закрытого S3: сервер кладёт в граф разовую
ссылку на чтение и sha256 файла (`backend/src/domains/flagship/lora.py`). Файл
качается один раз на воркер и лежит в кэше по sha256 (последние CACHE_KEEP
файлов); хэш сверяется до загрузки — подменённый или битый файл в граф не попадёт.

Ни ссылка (в ней подпись), ни имя файла в журнал не пишутся: только начало хэша.
"""

from __future__ import annotations

import hashlib
import os
import re
import urllib.request

import comfy.sd
import comfy.utils

CACHE_DIR = os.environ.get("NASTIA_LORA_CACHE", "/comfyui/models/loras/_flagship")
CACHE_KEEP = 8
MAX_BYTES = 4 * 1024**3
_SHA = re.compile(r"^[0-9a-f]{64}$")


def _evict() -> None:
    files = sorted(
        (os.path.join(CACHE_DIR, f) for f in os.listdir(CACHE_DIR) if f.endswith(".safetensors")),
        key=os.path.getmtime,
    )
    for path in files[:-CACHE_KEEP] if len(files) > CACHE_KEEP else []:
        try:
            os.remove(path)
        except OSError:
            pass


def cached_path(url: str, sha256: str) -> str:
    sha = (sha256 or "").strip().lower()
    if not _SHA.match(sha):
        raise ValueError("NastiaLoraFromUrl: sha256 — 64 hex-знака")
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{sha}.safetensors")
    if os.path.exists(path):
        os.utime(path)
        return path
    tmp = f"{path}.part{os.getpid()}"
    digest, size = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise ValueError("NastiaLoraFromUrl: файл больше потолка")
                digest.update(chunk)
                f.write(chunk)
        if digest.hexdigest() != sha:
            raise ValueError(f"NastiaLoraFromUrl: sha256 не сошёлся ({sha[:8]}…)")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(f"[nastia] LoRA {sha[:8]}… в кэше ({size // (1 << 20)} МБ)", flush=True)
    _evict()
    return path


class NastiaLoraFromUrl:
    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 — имя задаёт ComfyUI
        strength = {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "url": ("STRING", {"default": ""}),
                "sha256": ("STRING", {"default": ""}),
                "strength_model": ("FLOAT", strength),
                "strength_clip": ("FLOAT", strength),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    FUNCTION = "load"
    CATEGORY = "nastia"

    def load(self, model, clip, url, sha256, strength_model, strength_clip):
        lora = comfy.utils.load_torch_file(cached_path(url, sha256), safe_load=True)
        model_lora, clip_lora = comfy.sd.load_lora_for_models(model, clip, lora, strength_model, strength_clip)
        return (model_lora, clip_lora)


NODE_CLASS_MAPPINGS = {"NastiaLoraFromUrl": NastiaLoraFromUrl}
NODE_DISPLAY_NAME_MAPPINGS = {"NastiaLoraFromUrl": "LoRA флагмана (S3)"}
