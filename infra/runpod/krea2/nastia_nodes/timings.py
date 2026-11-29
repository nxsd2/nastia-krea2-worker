"""Тайминги узлов для ответа задачи (этап 1 «фото на боевой», 30 ноя).

Узлы (процесс ComfyUI) дописывают строку JSON; обработчик (`/handler.py`, другой процесс)
сбрасывает файл в начале задачи и кладёт строки в ответ (`nastia_timings`) — бэкенд считает
по ним долю промахов LoRA, время кодирования и т.п. Только числа и метки, без имён и ссылок.
Сбой записи генерацию не роняет.
"""

from __future__ import annotations

import json
import os

FILE = os.environ.get("NASTIA_TIMINGS_FILE", "/tmp/nastia_timings.jsonl")


def record(kind: str, **fields) -> None:
    try:
        with open(FILE, "a", encoding="utf-8") as file:
            file.write(json.dumps({"kind": kind, **fields}, ensure_ascii=False) + "\n")
    except OSError:
        pass
