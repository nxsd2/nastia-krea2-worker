"""Наши узлы ComfyUI для фото-воркера Krea 2.

* `NastiaLoraFromUrl` (флагманы, 27 ноя) — LoRA флагмана из закрытого S3 по разовой ссылке и
  sha256 (`backend/src/domains/flagship/lora.py`). Входы прежние — текущий бэкенд работает без
  изменений; с этапа 1 «фото на боевой» файл берётся через `lora_store` (кэш по объёму вместо
  «последних 8 файлов»).
* `NastiaLora` (этап 1, 30 ноя) — LoRA героини: кэш моделей RunPod (`heroines/<sha>.safetensors`
  боевого репо) → диск воркера → докачка по ссылке (`lora_store.resolve`). Последние
  `NASTIA_LORA_RAM_KEEP` LoRA держатся в памяти — повтор не читает файл заново.
* `NastiaSaveImage` (этап 1) — кадр в PNG или WebP с параметрами (`save_image.encode`); файл
  уходит в хранилище обработчиком (`/handler.py`) по разовым ссылкам из задачи.

Тайминги (откуда взята LoRA, секунды, МБ; время кодирования) — `timings.record`, обработчик
кладёт их в ответ. Ни ссылка (в ней подпись), ни имя файла в журнал не пишутся: только начало хэша.
"""

from __future__ import annotations

import os
import time
from collections import OrderedDict

import comfy.sd
import comfy.utils

from . import lora_store, save_image, timings

RAM_KEEP = max(0, int(os.environ.get("NASTIA_LORA_RAM_KEEP", "4")))
_ram: OrderedDict[str, dict] = OrderedDict()

_STRENGTH = {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}


def cached_path(url: str, sha256: str) -> str:
    """Файл LoRA флагмана по ссылке (прежний вход `NastiaLoraFromUrl`)."""
    return lora_store.resolve("", url, sha256).path


def _lora_tensors(name: str, url: str, sha256: str) -> tuple[dict, dict]:
    started = time.monotonic()
    sha = lora_store.check_sha(sha256)
    if sha in _ram:
        _ram.move_to_end(sha)
        lora_store.touch(sha)
        return _ram[sha], {"sha8": sha[:8], "source": "ram", "find_s": 0.0, "load_s": round(time.monotonic() - started, 3), "mb": None}
    found = lora_store.resolve(name, url, sha)
    loaded_at = time.monotonic()
    tensors = comfy.utils.load_torch_file(found.path, safe_load=True)
    info = {
        "sha8": sha[:8],
        "source": found.source,
        "find_s": round(found.seconds, 3),
        "load_s": round(time.monotonic() - loaded_at, 3),
        "mb": round(found.size / 1024**2, 1),
    }
    if RAM_KEEP:
        _ram[sha] = tensors
        while len(_ram) > RAM_KEEP:
            _ram.popitem(last=False)
    return tensors, info


class NastiaLora:
    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 — имя задаёт ComfyUI
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "name": ("STRING", {"default": ""}),
                "url": ("STRING", {"default": ""}),
                "sha256": ("STRING", {"default": ""}),
                "strength_model": ("FLOAT", _STRENGTH),
                "strength_clip": ("FLOAT", _STRENGTH),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    FUNCTION = "load"
    CATEGORY = "nastia"

    def load(self, model, clip, name, url, sha256, strength_model, strength_clip):
        tensors, info = _lora_tensors(name, url, sha256)
        applied_at = time.monotonic()
        model_lora, clip_lora = comfy.sd.load_lora_for_models(model, clip, tensors, strength_model, strength_clip)
        timings.record("lora", **info, apply_s=round(time.monotonic() - applied_at, 3))
        return (model_lora, clip_lora)


class NastiaLoraFromUrl:
    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 — имя задаёт ComfyUI
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "url": ("STRING", {"default": ""}),
                "sha256": ("STRING", {"default": ""}),
                "strength_model": ("FLOAT", _STRENGTH),
                "strength_clip": ("FLOAT", _STRENGTH),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    FUNCTION = "load"
    CATEGORY = "nastia"

    def load(self, model, clip, url, sha256, strength_model, strength_clip):
        lora = comfy.utils.load_torch_file(cached_path(url, sha256), safe_load=True)
        model_lora, clip_lora = comfy.sd.load_lora_for_models(model, clip, lora, strength_model, strength_clip)
        return (model_lora, clip_lora)


class NastiaSaveImage:
    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 — имя задаёт ComfyUI
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "nastia"}),
                "format": (list(save_image.FORMATS), {"default": "webp"}),
                "quality": ("INT", {"default": 90, "min": 1, "max": 100}),
                "lossless": ("BOOLEAN", {"default": False}),
                "method": ("INT", {"default": 4, "min": 0, "max": 6}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "nastia"

    def save(self, images, filename_prefix, format, quality, lossless, method):  # noqa: A002 — имя входа
        import folder_paths

        output_dir = folder_paths.get_output_directory()
        height, width = images[0].shape[0], images[0].shape[1]
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, output_dir, width, height)
        results = []
        for image in images:
            started = time.monotonic()
            data, ext = save_image.encode(image.cpu().numpy(), format, quality, lossless, method)
            seconds = time.monotonic() - started
            file = f"{filename}_{counter:05}_.{ext}"
            with open(os.path.join(folder, file), "wb") as out:
                out.write(data)
            timings.record("save", fmt=format, quality=int(quality), lossless=bool(lossless), s=round(seconds, 3), bytes=len(data))
            results.append({"filename": file, "subfolder": subfolder, "type": "output"})
            counter += 1
        return {"ui": {"images": results}}


NODE_CLASS_MAPPINGS = {
    "NastiaLoraFromUrl": NastiaLoraFromUrl,
    "NastiaLora": NastiaLora,
    "NastiaSaveImage": NastiaSaveImage,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NastiaLoraFromUrl": "LoRA флагмана (S3)",
    "NastiaLora": "LoRA героини (кэш моделей / диск / ссылка)",
    "NastiaSaveImage": "Сохранить кадр (PNG/WebP)",
}
