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

Запись (этап 2, 30 ноя): кадр и миниатюра — параллельно, через одну сессию `requests` на воркер
(TLS к хранилищу — раз на воркер, а не на каждый PUT). Миниатюра считается до записи (≈0,1 с CPU);
кадр не лёг — base64, миниатюра тогда сирота в хранилище (ключ не отдаётся, безвредно).

Паспорт воркера `nastia_worker` в каждом ответе: карта (`nvidia-smi`), `NASTIA_COMFY_ARGS`,
`NASTIA_LORA_THREADS` — бэкенд и замеры видят, на чём и с какими флагами считалось; `jobs` —
номер задачи этого процесса (1 = холодный старт, этап 3: доля холодных в метриках), `hf_env` —
есть ли ключ HF для запасной докачки LoRA (да/нет; сам ключ — никогда).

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
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit

import comfy_stock_handler as stock
import requests
from PIL import Image
from requests.adapters import HTTPAdapter

# Стоковый обработчик печатает возврат `upload_image` в журнал («Uploaded … to S3: …»), поэтому
# возвращаем только метку-жетон: ни кадр base64 (мегабайты, содержимое человека), ни ключ в журнал
# не попадают; `_relabel` подставляет их по жетону.
SLOT_MARK = "nastia-slot:"
PUT_ATTEMPTS = 3
PUT_PAUSES = (2.0, 6.0)
PUT_TIMEOUT = (10, 120)  # соединение, ответ (картинка — мегабайты)
TIMINGS_FILE = os.environ.get("NASTIA_TIMINGS_FILE", "/tmp/nastia_timings.jsonl")
ROLES = ("image", "thumb")

# Быстрый старт (1 дек): метки фаз запуска пишет nastia_start.sh («ключ=значение»); задача №1
# процесса дожидается ComfyUI своим опросом (метка «ComfyUI готов») и отдаёт фазы в паспорте
# `boot` — секунды от старта контейнера. Так видно, из чего состоит оплачиваемый запуск.
BOOT_FILE = os.environ.get("NASTIA_BOOT_FILE", "/tmp/nastia_boot.txt")
COMFY_HOST = os.environ.get("COMFY_HOST", "127.0.0.1:8188")
COMFY_READY_WAIT_S = 180.0
HANDLER_IMPORTED_AT = time.time()

# Прогрев соединения с хранилищем (1 дек): пока карта рисует, та же сессия `_http` заранее
# открывает соединение (TCP + TLS) с хостом ссылок — PUT кадра идёт по готовому. Выкл:
# NASTIA_PREWARM=0. Ссылка (подпись) не уходит: лёгкий HEAD на корень хоста; ответ не важен.
PREWARM_TIMEOUT = (3, 3)

# = backend/src/infra/images/thumbnail.py (THUMB_MAX_EDGE_PX, quality, method) — сверяет тест.
THUMB_MAX_EDGE_PX = 640
THUMB_QUALITY = 85
THUMB_METHOD = 4

# Одна сессия на воркер: соединение с хранилищем живёт между PUT и между задачами.
_http = requests.Session()
_http.mount("https://", HTTPAdapter(pool_connections=2, pool_maxsize=4))
_events_lock = threading.Lock()

_targets: list[dict[str, str]] = []
_slots: dict[str, dict[str, Any]] = {}
_events: list[dict[str, Any]] = []
_failed = 0
_jobs = 0
_boot: dict[str, Any] = {}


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
            answer = _http.put(
                target["url"],
                data=data,
                headers={"Content-Type": target["content_type"], "Content-Length": str(len(data))},
                timeout=PUT_TIMEOUT,
            )
            if answer.status_code in (200, 201, 204):
                print(f"nastia-upload - {target['role']} {target['ext']} {len(data)} Б положен (попытка {attempt + 1})")
                with _events_lock:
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
        thumb = _take("thumb", "webp")
        small: bytes | None = None
        if thumb is not None:
            try:
                started = time.monotonic()
                small = thumbnail_bytes(data)
                with _events_lock:
                    _events.append({"kind": "thumb", "s": round(time.monotonic() - started, 3), "bytes": len(small)})
            except Exception as error:  # noqa: BLE001 — без миниатюры картинка всё равно годна
                print(f"nastia-upload - миниатюра не собрана: {type(error).__name__}")
        with ThreadPoolExecutor(max_workers=2) as pool:
            frame_job = pool.submit(_put, data, target)
            thumb_job = pool.submit(_put, small, thumb) if small is not None and thumb is not None else None
            try:
                frame_job.result()
            except RuntimeError as error:
                _failed += 1
                print(f"nastia-upload - кадр отдаю base64: {error}")
                return _slot({"type": "base64", "data": base64.b64encode(data).decode("ascii")})
            extra: dict[str, Any] = {"type": "s3_key", "data": target["key"], "bytes": len(data)}
            if thumb_job is not None:
                try:
                    thumb_job.result()
                    extra["thumb_key"] = thumb["key"]
                except RuntimeError as error:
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


@lru_cache(maxsize=1)
def _gpu_name() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    lines = out.stdout.strip().splitlines() if out.returncode == 0 else []
    return lines[0].strip() if lines else "unknown"


def _prewarm_enabled() -> bool:
    return os.environ.get("NASTIA_PREWARM", "1").strip() != "0"


def _origins(targets: list[dict[str, str]]) -> list[str]:
    """Корни хостов ссылок (схема + хост[:порт]) — по одному на ссылку: кадр и миниатюра идут
    параллельно, им нужно два готовых соединения. Путь и подпись ссылки сюда не попадают."""
    found = []
    for target in targets:
        parts = urlsplit(target["url"])
        if parts.scheme == "https" and parts.netloc:
            found.append(f"https://{parts.netloc}/")
    return found


def _prewarm(origin: str, job_no: int) -> None:
    started = time.monotonic()
    ok = True
    try:
        _http.head(origin, timeout=PREWARM_TIMEOUT, allow_redirects=False)
    except requests.RequestException:
        ok = False
    with _events_lock:
        if job_no == _jobs:  # поток прошлой задачи в чужой ответ не пишет
            _events.append({"kind": "prewarm", "s": round(time.monotonic() - started, 3), "ok": ok})


def _spawn(fn: Any, *args: Any) -> None:
    """Фоновый поток (тесты подменяют на прямой вызов)."""
    threading.Thread(target=fn, args=args, daemon=True).start()


def _start_prewarm(targets: list[dict[str, str]]) -> None:
    if not _prewarm_enabled():
        return
    for origin in _origins(targets):
        _spawn(_prewarm, origin, _jobs)


def _wait_comfy() -> float | None:
    """Ждать, пока ComfyUI ответит (задача №1 после холодного старта); время готовности или None."""
    deadline = time.monotonic() + COMFY_READY_WAIT_S
    url = f"http://{COMFY_HOST}/"
    while time.monotonic() < deadline:
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return time.time()
        except requests.RequestException:
            pass
        time.sleep(0.05)
    return None


def _read_boot() -> dict[str, str]:
    found: dict[str, str] = {}
    try:
        with open(BOOT_FILE, encoding="utf-8") as file:
            for line in file:
                key, sep, value = line.strip().partition("=")
                if sep and key:
                    found[key] = value
    except OSError:
        pass
    return found


def _boot_passport(job_start: float, comfy_ready: float | None, job_done: float) -> dict[str, Any]:
    """Фазы запуска в секундах от старта контейнера (t0; нет — от старта скрипта)."""
    raw = _read_boot()

    def num(value: Any) -> float | None:
        try:
            return float(str(value).replace(",", "."))
        except (TypeError, ValueError):
            return None

    base = num(raw.get("t0")) or num(raw.get("start_sh")) or HANDLER_IMPORTED_AT
    stamps = {key: num(value) for key, value in raw.items()
              if key in ("start_sh", "comfy_launch", "handler_launch", "gpu_check_ok", "gpu_check_fail", "prefetch_done")}
    stamps.update({"handler_import": HANDLER_IMPORTED_AT, "job1_start": job_start,
                   "comfy_ready": comfy_ready, "job1_done": job_done})
    boot: dict[str, Any] = {key: round(value - base, 2) for key, value in stamps.items() if value is not None}
    for key in ("prefetch_files", "prefetch_bytes"):
        value = num(raw.get(key))
        if value is not None:
            boot[key] = int(value)
    if raw.get("prefetch") and num(raw.get("prefetch")) is None:
        boot["prefetch"] = raw["prefetch"]  # skip_memory / skip_empty
    return boot


def _passport() -> dict[str, Any]:
    return {
        "gpu": _gpu_name(),
        "comfy_args": os.environ.get("NASTIA_COMFY_ARGS", ""),
        "lora_threads": os.environ.get("NASTIA_LORA_THREADS", "8"),
        "jobs": _jobs,
        "hf_env": bool(os.environ.get("NASTIA_HF_TOKEN", "").strip()),
        "prewarm": _prewarm_enabled(),
        **({"boot": _boot} if _boot else {}),
    }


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
    if isinstance(result, dict):
        if rows:
            result["nastia_timings"] = rows
        result["nastia_worker"] = _passport()
    return result


def _run_stock(job: dict) -> Any:
    """Стоковый обработчик; задача №1 процесса ещё и снимает фазы запуска (паспорт `boot`)."""
    if _jobs != 1:
        return stock.handler(job)
    started = time.time()
    ready = _wait_comfy()
    result = stock.handler(job)
    _boot.update(_boot_passport(started, ready, time.time()))
    return result


def handler(job: dict) -> Any:
    global _targets, _failed, _jobs
    _jobs += 1
    job_input = job.get("input")
    raw = job_input.pop("nastia_upload", None) if isinstance(job_input, dict) else None
    _targets, _failed = _clean_targets(raw), 0
    _slots.clear()
    _events.clear()
    _boot.clear()
    _reset_timings()
    if not _targets:
        return _attach_timings(_run_stock(job))
    _start_prewarm(_targets)
    saved_bucket = os.environ.get("BUCKET_ENDPOINT_URL")
    saved_upload = stock.rp_upload
    os.environ["BUCKET_ENDPOINT_URL"] = "nastia-presigned"
    stock.rp_upload = _Uploader
    print(f"nastia-upload - ссылок на запись: {len(_targets)}")
    try:
        return _attach_timings(_relabel(_run_stock(job)))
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
