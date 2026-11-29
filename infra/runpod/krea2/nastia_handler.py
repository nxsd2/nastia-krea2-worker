"""Обработчик фото-воркера (этап 1 «фото на боевой», 30 ноя): стоковый worker-comfyui 5.10.0 +
картинка и миниатюра в наше ведро по подписанным ссылкам.

Зачем. Без ссылок картинка (PNG 3–5 МБ) идёт base64 через вебхук в бэкенд, тот её раскодирует,
кладёт в хранилище и делает миниатюру — мегабайты через бэкенд на каждую картинку, при 300к MAU
это риск памяти. Со ссылками бэкенд получает только ключи и размеры.

Как — тем же путём, что видео-воркер (`infra/runpod/video/nastia_handler.py`, с 9 ноя):
стоковый `handler.py` переименован в образе в `comfy_stock_handler.py`; на время задачи со
ссылками ставим `BUCKET_ENDPOINT_URL` и подменяем его `rp_upload` своим загрузчиком. Ключей от
ведра на воркере нет: бэкенд кладёт в задачу `input.nastia_upload.targets` —
`{"role": "image" | "thumb", "ext", "content_type", "key", "url"}`, каждая ссылка пишет ровно
свой ключ.

* файл кадра со ссылкой `image` своего расширения → PUT; в ответе
  `{"type": "s3_key", "data": <ключ>, "bytes": N, "thumb_key"?: <ключ>}`;
* ссылка `thumb` (webp) → миниатюра из того же файла — **те же числа, что у бэкенда**
  (`backend/src/infra/images/thumbnail.py`: длинное ребро 640, WebP q85 method 4, LANCZOS;
  тест сверяет байты); не вышла — картинка всё равно ключом, без `thumb_key`;
* PUT кадра не удался после повторов → кадр base64 в ответе, `nastia_upload_failed` = число:
  **картинка не теряется** (у видео — ошибка: ролик в ответ не влезает, картинка влезает);
* задача без ссылок (текущий бэкенд) — стоковый путь без изменений.

Тайминги: узлы пишут строки в `NASTIA_TIMINGS_FILE` (`nastia_nodes/timings.py`); файл
сбрасывается в начале задачи, строки + PUT/миниатюра — в ответ `nastia_timings`.

❗️Ссылки и имена файлов — не в журнал: только роль, размер, номер попытки, код.
"""

from __future__ import annotations

import base64
import io
import json
import os
import secrets
import time
from typing import Any

import comfy_stock_handler as stock
import requests
from PIL import Image

# Стоковый обработчик печатает возврат `upload_image` в журнал («Uploaded … to S3: …»), поэтому
# возвращаем только метку-жетон: ни кадр base64 (мегабайты, содержимое человека), ни ключ в журнал
# не попадают; `_relabel` подставляет их по жетону.
SLOT_MARK = "nastia-slot:"
PUT_ATTEMPTS = 3
PUT_PAUSES = (2.0, 6.0)
PUT_TIMEOUT = (10, 120)  # соединение, ответ (картинка — мегабайты)
TIMINGS_FILE = os.environ.get("NASTIA_TIMINGS_FILE", "/tmp/nastia_timings.jsonl")
ROLES = ("image", "thumb")

# = backend/src/infra/images/thumbnail.py (THUMB_MAX_EDGE_PX, quality, method) — сверяет тест.
THUMB_MAX_EDGE_PX = 640
THUMB_QUALITY = 85
THUMB_METHOD = 4

_targets: list[dict[str, str]] = []
_slots: dict[str, dict[str, Any]] = {}
_events: list[dict[str, Any]] = []
_failed = 0


def _clean_targets(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, dict):
        return []
    found = []
    for target in raw.get("targets") or []:
        if not isinstance(target, dict):
            continue
        role, ext, content_type, key, url = (str(target.get(k) or "") for k in ("role", "ext", "content_type", "key", "url"))
        role = role or "image"
        if role in ROLES and ext and content_type and key and not key.startswith("/") and ".." not in key and url.startswith("https://"):
            found.append({"role": role, "ext": ext.lower(), "content_type": content_type, "key": key, "url": url})
    return found


def _take(role: str, ext: str) -> dict[str, str] | None:
    for index, target in enumerate(_targets):
        if target["role"] == role and target["ext"] == ext:
            return _targets.pop(index)
    return None


def _put(data: bytes, target: dict[str, str]) -> None:
    started = time.monotonic()
    last: Exception | None = None
    for attempt in range(PUT_ATTEMPTS):
        try:
            answer = requests.put(
                target["url"],
                data=data,
                headers={"Content-Type": target["content_type"], "Content-Length": str(len(data))},
                timeout=PUT_TIMEOUT,
            )
            if answer.status_code in (200, 201, 204):
                print(f"nastia-upload - {target['role']} {target['ext']} {len(data)} Б положен (попытка {attempt + 1})")
                _events.append({"kind": "put", "role": target["role"], "s": round(time.monotonic() - started, 3), "bytes": len(data), "attempts": attempt + 1})
                return
            last = RuntimeError(f"хранилище ответило {answer.status_code}")
            if answer.status_code < 500 and answer.status_code != 429:
                break  # 403 (истекла/не та подпись) повтором не лечится
        except requests.RequestException as error:
            last = RuntimeError(f"сеть: {type(error).__name__}")
        if attempt < PUT_ATTEMPTS - 1:
            time.sleep(PUT_PAUSES[min(attempt, len(PUT_PAUSES) - 1)])
    raise RuntimeError(f"{target['role']} {target['ext']} {len(data)} Б не положен в хранилище: {last}")


def thumbnail_bytes(data: bytes) -> bytes:
    """Миниатюра как у бэкенда (`build_thumbnail_bytes`): вписать в 640, WebP q85 method 4."""
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
        longest = max(image.size)
        if longest > THUMB_MAX_EDGE_PX:
            ratio = THUMB_MAX_EDGE_PX / longest
            size = (max(1, int(round(image.width * ratio))), max(1, int(round(image.height * ratio))))
            image = image.resize(size, Image.Resampling.LANCZOS)
        out = io.BytesIO()
        image.save(out, format="WEBP", quality=THUMB_QUALITY, method=THUMB_METHOD)
        return out.getvalue()


class _Uploader:
    """Подмена `runpod.serverless.utils.rp_upload` для стокового обработчика."""

    @staticmethod
    def upload_image(job_id: str, path: str) -> str:  # noqa: ARG004 — подпись стокового вызова
        global _failed
        ext = os.path.splitext(path)[1].lstrip(".").lower()
        with open(path, "rb") as file:
            data = file.read()
        target = _take("image", ext)
        if target is None:
            return _slot({"type": "base64", "data": base64.b64encode(data).decode("ascii")})
        try:
            _put(data, target)
        except RuntimeError as error:
            _failed += 1
            print(f"nastia-upload - кадр отдаю base64: {error}")
            return _slot({"type": "base64", "data": base64.b64encode(data).decode("ascii")})
        extra: dict[str, Any] = {"type": "s3_key", "data": target["key"], "bytes": len(data)}
        thumb = _take("thumb", "webp")
        if thumb is not None:
            try:
                started = time.monotonic()
                small = thumbnail_bytes(data)
                _events.append({"kind": "thumb", "s": round(time.monotonic() - started, 3), "bytes": len(small)})
                _put(small, thumb)
                extra["thumb_key"] = thumb["key"]
            except Exception as error:  # noqa: BLE001 — без миниатюры картинка всё равно годна
                print(f"nastia-upload - миниатюра не положена: {type(error).__name__}")
        return _slot(extra)


def _slot(fields: dict[str, Any]) -> str:
    token = secrets.token_hex(8)
    _slots[token] = fields
    return SLOT_MARK + token


def _relabel(result: Any) -> Any:
    if not isinstance(result, dict):
        return result
    for item in result.get("images") or []:
        if not isinstance(item, dict) or not isinstance(item.get("data"), str):
            continue
        data = item["data"]
        if data.startswith(SLOT_MARK) and data[len(SLOT_MARK) :] in _slots:
            item.update(_slots[data[len(SLOT_MARK) :]])
    if _failed:
        result["nastia_upload_failed"] = _failed
    return result


def _reset_timings() -> None:
    try:
        os.remove(TIMINGS_FILE)
    except OSError:
        pass


def _attach_timings(result: Any) -> Any:
    rows: list[dict[str, Any]] = []
    try:
        with open(TIMINGS_FILE, encoding="utf-8") as file:
            for line in file:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    rows.extend(_events)
    if rows and isinstance(result, dict):
        result["nastia_timings"] = rows
    return result


def handler(job: dict) -> Any:
    global _targets, _failed
    job_input = job.get("input")
    raw = job_input.pop("nastia_upload", None) if isinstance(job_input, dict) else None
    _targets, _failed = _clean_targets(raw), 0
    _slots.clear()
    _events.clear()
    _reset_timings()
    if not _targets:
        return _attach_timings(stock.handler(job))
    saved_bucket = os.environ.get("BUCKET_ENDPOINT_URL")
    saved_upload = stock.rp_upload
    os.environ["BUCKET_ENDPOINT_URL"] = "nastia-presigned"
    stock.rp_upload = _Uploader
    print(f"nastia-upload - ссылок на запись: {len(_targets)}")
    try:
        return _attach_timings(_relabel(stock.handler(job)))
    finally:
        stock.rp_upload = saved_upload
        if saved_bucket is None:
            os.environ.pop("BUCKET_ENDPOINT_URL", None)
        else:
            os.environ["BUCKET_ENDPOINT_URL"] = saved_bucket
        _targets = []


if __name__ == "__main__":
    import runpod

    print("nastia-upload - фото-обработчик со ссылками на запись")
    runpod.serverless.start({"handler": handler})
