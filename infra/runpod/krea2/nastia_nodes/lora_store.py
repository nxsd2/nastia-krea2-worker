"""Файл LoRA на фото-воркере (этап 1 «фото на боевой», 30 ноя).

Порядок поиска (`resolve`):
1. **кэш моделей RunPod** — файл боевого репо моделей (`loras/heroines/<sha256>.safetensors`,
   на воркере заранее, 0 с на закачку). Хэш не считается: файл из нашего репо, имя = хэш,
   а 0,3–0,5 с на 228 МБ легли бы в цену каждой картинки;
2. **диск воркера** — докачанные раньше, `CACHE_DIR/<sha256>.safetensors`;
3. **докачка с HF** (этап 3) — пока героиня ещё не в Model эндпоинта: тот же репо
   (`NASTIA_MODELS_REPO`, ветка main, `loras/<имя>`), ключ «только чтение» `NASTIA_HF_TOKEN`.
   HF переадресует на свой CDN — ключ туда не уходит (`_DropAuthOnHostChange`), части идут
   прямо на CDN. Нет настроек / сбой / хэш не тот — дальше;
4. **докачка по разовой ссылке** (наше хранилище) — последний запас: части по 16 МБ
   в несколько потоков (Range), хэш сверяется, файл кладётся на диск.

Кэш докачанных — по объёму (`NASTIA_LORA_CACHE_GB`) и свободному месту диска
(`NASTIA_DISK_RESERVE_GB`), самые давние уходят первыми (раньше — «последние 8 файлов»).

Без импортов ComfyUI: проверяется тестами бэкенда (`backend/tests/test_krea2_lora_store.py`).
❗️Ни ссылка (в ней подпись), ни имя файла в журнал не пишутся: только начало хэша, МБ, секунды.
"""

from __future__ import annotations

import hashlib
import http.client
import math
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

LORAS_DIR = os.environ.get("NASTIA_LORAS_DIR", "/comfyui/models/loras")
CACHE_DIR = os.environ.get("NASTIA_LORA_CACHE", "/comfyui/models/loras/_flagship")
CACHE_BYTES = int(float(os.environ.get("NASTIA_LORA_CACHE_GB", "20")) * 1024**3)
RESERVE_BYTES = int(float(os.environ.get("NASTIA_DISK_RESERVE_GB", "3")) * 1024**3)
THREADS = max(1, int(os.environ.get("NASTIA_LORA_THREADS", "8")))
PART_BYTES = 16 * 1024**2
MAX_BYTES = 4 * 1024**3
TIMEOUT = 120
PART_ATTEMPTS = 3
STALE_PART_SECONDS = 600
HF_BASE = "https://huggingface.co"

_SHA = re.compile(r"^[0-9a-f]{64}$")
_NAME = re.compile(r"^[a-z0-9_\-]+(/[a-z0-9_\-]+)*\.safetensors$")


@dataclass(frozen=True)
class Found:
    path: str
    source: str  # "model_cache" | "disk" | "hf" | "download"
    seconds: float
    size: int


class _DropAuthOnHostChange(urllib.request.HTTPRedirectHandler):
    """Переадресация на другой хост (HF → CDN) — без ключа: urllib переносит его как есть."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


_OPENER = urllib.request.build_opener(_DropAuthOnHostChange)


def _open(url: str, headers: dict[str, str]):
    return _OPENER.open(urllib.request.Request(url, headers=headers), timeout=TIMEOUT)


def _host(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc


def _hf_source(name: str) -> tuple[str, dict[str, str]] | None:
    """Адрес файла в репо моделей на HF и заголовок с ключом; настроек нет — None."""
    repo = os.environ.get("NASTIA_MODELS_REPO", "").strip()
    token = os.environ.get("NASTIA_HF_TOKEN", "").strip()
    name = (name or "").strip()
    if not repo or not token or not name:
        return None
    return f"{HF_BASE}/{repo}/resolve/main/loras/{urllib.parse.quote(name)}", {"Authorization": f"Bearer {token}"}


def _reason(error: BaseException) -> str:
    return str(error.code) if isinstance(error, urllib.error.HTTPError) else type(error).__name__


def check_sha(sha256: str) -> str:
    sha = (sha256 or "").strip().lower()
    if not _SHA.match(sha):
        raise ValueError("NastiaLora: sha256 — 64 hex-знака")
    return sha


def _local(name: str) -> str | None:
    name = (name or "").strip()
    if not name:
        return None
    if not _NAME.match(name):
        raise ValueError("NastiaLora: имя — путь в папке loras вида heroines/<sha256>.safetensors")
    path = os.path.join(LORAS_DIR, name)
    return path if os.path.exists(path) else None


def resolve(name: str, url: str, sha256: str) -> Found:
    started = time.monotonic()
    sha = check_sha(sha256)
    local = _local(name)
    if local:
        return Found(local, "model_cache", time.monotonic() - started, os.path.getsize(local))
    os.makedirs(CACHE_DIR, exist_ok=True)
    cached = os.path.join(CACHE_DIR, f"{sha}.safetensors")
    if os.path.exists(cached):
        os.utime(cached)
        return Found(cached, "disk", time.monotonic() - started, os.path.getsize(cached))
    hf = _hf_source(name)
    if hf is not None:
        try:
            size = _download(hf[0], sha, cached, hf[1])
        except Exception as error:  # noqa: BLE001 — запас: дальше по ссылке; в журнал — только код
            print(f"[nastia] LoRA {sha[:8]}… с HF не взялась ({_reason(error)}), дальше — по ссылке", flush=True)
        else:
            return _done(cached, "hf", started, size, sha)
    if not (url or "").strip():
        raise FileNotFoundError(f"NastiaLora: LoRA {sha[:8]}… нет ни в кэше моделей, ни на диске, ни на HF, ссылки нет")
    return _done(cached, "download", started, _download(url.strip(), sha, cached), sha)


def _done(path: str, source: str, started: float, size: int, sha: str) -> Found:
    seconds = time.monotonic() - started
    print(f"[nastia] LoRA {sha[:8]}… докачана ({source}): {size / 1024**2:.0f} МБ за {seconds:.1f} с", flush=True)
    return Found(path, source, seconds, size)


def _probe(url: str, headers: dict[str, str]) -> tuple[int, bool, str]:
    """Размер файла, поддержка частей и адрес после переадресаций: GET первого байта
    (HEAD подпись GET-ссылки не пускает)."""
    with _open(url, {**headers, "Range": "bytes=0-0"}) as answer:
        geturl = getattr(answer, "geturl", None)
        final = (geturl() if callable(geturl) else None) or url
        if answer.status == 206:
            return int(answer.headers["Content-Range"].rsplit("/", 1)[1]), True, final
        length = answer.headers.get("Content-Length")
        return (int(length) if length else -1), False, final


def touch(sha256: str) -> None:
    """Попадание в память узла — файл на диске тоже «свежий» (иначе ходовые уходят первыми)."""
    try:
        os.utime(os.path.join(CACHE_DIR, f"{check_sha(sha256)}.safetensors"))
    except OSError:
        pass


def _make_room(need: int) -> None:
    files = []
    for entry in os.listdir(CACHE_DIR):
        path = os.path.join(CACHE_DIR, entry)
        if ".part" in entry:  # брошенная докачка (воркер упал посреди) — место не держит
            try:
                if time.time() - os.path.getmtime(path) > STALE_PART_SECONDS:
                    os.remove(path)
            except OSError:
                pass
            continue
        if entry.endswith(".safetensors"):
            path = os.path.join(CACHE_DIR, entry)
            files.append((os.path.getmtime(path), os.path.getsize(path), path))
    files.sort()
    used = sum(size for _, size, _ in files)

    def short_of_space() -> bool:
        return shutil.disk_usage(CACHE_DIR).free - need < RESERVE_BYTES

    while files and (used + need > CACHE_BYTES or short_of_space()):
        _, size, path = files.pop(0)
        try:
            os.remove(path)
            used -= size
        except OSError:
            pass
    if short_of_space():
        raise OSError("NastiaLora: мало места на диске воркера для LoRA")


def _get_part(url: str, fd: int, start: int, end: int, headers: dict[str, str]) -> None:
    last: Exception | None = None
    for attempt in range(PART_ATTEMPTS):
        try:
            with _open(url, {**headers, "Range": f"bytes={start}-{end}"}) as answer:
                if answer.status != 206:
                    raise OSError(f"часть: ответ {answer.status}")
                data = answer.read()
            if len(data) != end - start + 1:
                raise OSError("часть: не та длина")
            os.pwrite(fd, data, start)
            return
        except (OSError, http.client.HTTPException) as error:  # URLError, таймауты; IncompleteRead — HTTPException
            last = error
            time.sleep(0.5 * (attempt + 1))
    raise OSError(f"NastiaLora: часть файла не скачалась ({type(last).__name__})")


def _download(url: str, sha: str, path: str, headers: dict[str, str] | None = None) -> int:
    headers = headers or {}
    size, ranges, final = _probe(url, headers)
    if _host(final) != _host(url):
        # Переадресовали (HF → CDN, ссылка подписана): части — прямо туда и без ключа.
        url, headers = final, {}
    if size > MAX_BYTES:
        raise ValueError("NastiaLora: файл больше потолка")
    _make_room(max(size, 0))
    tmp = f"{path}.part{os.getpid()}"
    try:
        if ranges and size > 0:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                os.ftruncate(fd, size)
                bounds = [(s, min(s + PART_BYTES, size) - 1) for s in range(0, size, PART_BYTES)]
                workers = min(THREADS, math.ceil(size / PART_BYTES))
                pool = ThreadPoolExecutor(max_workers=workers)
                try:
                    for future in [pool.submit(_get_part, url, fd, s, e, headers) for s, e in bounds]:
                        future.result()
                finally:  # упала часть — остальные не ждём (идущие доработают, очередь снимается)
                    pool.shutdown(wait=True, cancel_futures=True)
            finally:
                os.close(fd)
            digest = hashlib.sha256()
            with open(tmp, "rb") as file:
                while chunk := file.read(8 << 20):
                    digest.update(chunk)
        else:
            digest, size = hashlib.sha256(), 0
            with _open(url, headers) as answer, open(tmp, "wb") as file:
                while chunk := answer.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise ValueError("NastiaLora: файл больше потолка")
                    digest.update(chunk)
                    file.write(chunk)
        if digest.hexdigest() != sha:
            raise ValueError(f"NastiaLora: sha256 не сошёлся ({sha[:8]}…)")
        os.replace(tmp, path)
        return size
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
