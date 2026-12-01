# Старт фото-воркера Krea 2 (CMD образа): модели из кэша моделей RunPod (HF-репо
# моделей эндпоинта) → папки ComfyUI → стоковый /start.sh.
#
# До 27 окт жил вне репо (tools/krea2/worker_start.sh). Отличия от той копии:
# + папка checkpoints — для CheckpointLoaderSimple (полигон: «Добавить файл»
#   кладёт чекпоинты в checkpoints/ репо моделей);
# + снимок репо — самый свежий: после «Edit Endpoint → Save» в кэше может
#   остаться и прежний снимок, а `ls | head -1` брал первый по алфавиту;
# + пустая папка не даёт битой ссылки «*»;
# − имена файлов в журнал воркера не печатаются (LoRA и модели — содержимое
#   владельца, правило 27 окт): только число файлов в каждой папке.
# Кэш по маске (29 ноя): после переименования аккаунта HF (nexside → gloriansomber) RunPod
# пишет модель эндпоинта под новым именем — по старому пути снимка нет, воркер без моделей.
#
# Этап 1 «фото на боевой» (30 ноя):
# * репо — из настройки шаблона NASTIA_MODELS_REPO («владелец/имя» или «имя»): боевая и
#   стенд — лёгкий `nastia-prod-models`, полигон — без настройки (прежний `nastia-krea2`).
#   Ищется по ИМЕНИ репо, владелец любой — переименование аккаунта HF не ломает старт;
# * LoRA героинь — папка `loras/heroines/` снимка (ComfyUI видит `heroines/<sha256>.safetensors`),
#   в журнал — их число;
# * пути — переменными (NASTIA_HF_HUB, NASTIA_COMFY_MODELS, NASTIA_START) только ради теста
#   backend/tests/test_krea2_worker_start.py; в образе — значения по умолчанию.
#
# Быстрый старт (1 дек): метка старта контейнера NASTIA_T0 — до любых действий (фазы
# запуска считаются от неё, паспорт задачи №1); дальше — /nastia/nastia_start.sh вместо
# стокового /start.sh. Откат без пересборки: в шаблоне NASTIA_START=/start.sh.
if [ -n "${EPOCHREALTIME:-}" ]; then export NASTIA_T0="${EPOCHREALTIME/,/.}"; else NASTIA_T0="$(date +%s)"; export NASTIA_T0; fi
HUB=${NASTIA_HF_HUB:-/runpod-volume/huggingface-cache/hub}
MODELS=${NASTIA_COMFY_MODELS:-/comfyui/models}
REPO_NAME=${NASTIA_MODELS_REPO:-nastia-krea2}
REPO_NAME=${REPO_NAME##*/}
SNAP=$(ls -dt "$HUB"/models--*--"$REPO_NAME"/snapshots/*/ 2>/dev/null | head -1)
echo "krea2: repo=$REPO_NAME snapshot=$(basename "${SNAP:-НЕТ}")"
if [ -z "$SNAP" ]; then ls -la "$(dirname "$HUB")" "$HUB" 2>&1 | head -20; fi
for d in diffusion_models checkpoints loras text_encoders vae; do
  mkdir -p "$MODELS/$d"
  n=0
  if [ -n "$SNAP" ] && [ -d "$SNAP$d" ]; then
    for f in "$SNAP$d"/*; do
      [ -e "$f" ] || continue
      ln -sf "$f" "$MODELS/$d/" && n=$((n + 1))
    done
  fi
  echo "krea2: $d — файлов: $n"
done
if [ -d "$MODELS/loras/heroines" ]; then
  echo "krea2: loras/heroines — файлов: $(find -L "$MODELS/loras/heroines" -maxdepth 1 -name '*.safetensors' | wc -l | tr -d ' ')"
fi
exec "${NASTIA_START:-/nastia/nastia_start.sh}"
