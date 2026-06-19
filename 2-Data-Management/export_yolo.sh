#!/bin/bash
# Експорт датасету з Label Studio у форматі YOLO.
#
# Скрипт робить дві речі:
#   1) через API Label Studio створює та завантажує YOLO-експорт (мітки);
#   2) для кожного РОЗМІЧЕНОГО завдання дотягує оригінал зображення (спершу з
#      S3-бакета, інакше — з локального сховища Label Studio) і складає
#      повноцінний YOLO-датасет у теці dataset/ (images/ + labels/).
#
# Використання:
#   export LS_TOKEN=<ваш Personal Access Token>
#   ./export_yolo.sh [project_id]
#
# Тільки мітки, без завантаження зображень:
#   ./export_yolo.sh [project_id] --no-images
#
# Залежності: curl, python3, unzip, aws cli.
set -e

# --- Налаштування (за потреби перевизначаються змінними середовища) ---
LS_URL="${LABEL_STUDIO_URL:-http://localhost:8080}"
SOURCE_BUCKET="${SOURCE_BUCKET:-cars-dataset}"     # бакет з оригіналами зображень
AWS_PROFILE_NAME="${AWS_PROFILE_NAME:-mlops-set-local}"  # AWS-профіль для S3
IMG_EXT="${IMG_EXT:-png}"                          # розширення зображень у бакеті
OUTPUT_DIR="dataset"                               # тека з готовим датасетом

# --- Аргументи: [project_id] [--no-images] ---
PROJECT_ID=1        # ID проєкту (за замовчуванням 1)
WITH_IMAGES=true    # завантажувати зображення; вимикається прапорцем --no-images
for arg in "$@"; do
  case "$arg" in
    --no-images|--labels-only) WITH_IMAGES=false ;;
    *) PROJECT_ID="$arg" ;;
  esac
done

LS_TOKEN="${LS_TOKEN:-}"
if [ -z "$LS_TOKEN" ]; then
  echo "Помилка: не задано токен."
  echo "Створіть Personal Access Token у Label Studio (Account & Settings) і виконайте:"
  echo "  export LS_TOKEN=<ваш токен>"
  echo "  ./export_yolo.sh [project_id]"
  exit 1
fi

# --- 1. Обмінюємо PAT на короткоживучий access-токен ---
echo "Отримуємо access-токен..."
ACCESS_TOKEN=$(curl -s -X POST "$LS_URL/api/token/refresh" \
  -H "Content-Type: application/json" \
  -d "{\"refresh\": \"$LS_TOKEN\"}" | grep -o '"access":"[^"]*"' | cut -d'"' -f4 || true)
if [ -z "$ACCESS_TOKEN" ]; then
  echo "Помилка: не вдалося отримати access-токен."
  echo "Перевірте правильність токена та доступність Label Studio ($LS_URL)."
  exit 1
fi
AUTH="Authorization: Bearer $ACCESS_TOKEN"

# --- 2. Створюємо снапшот експорту ---
echo "Створюємо снапшот експорту для проєкту #$PROJECT_ID..."
EXPORT_ID=$(curl -s -X POST "$LS_URL/api/projects/$PROJECT_ID/exports/" \
  -H "$AUTH" -H "Content-Type: application/json" -d '{}' \
  | python3 -c "import sys, json; print(json.load(sys.stdin).get('id', ''))")
if [ -z "$EXPORT_ID" ]; then
  echo "Помилка: не вдалося створити снапшот експорту."
  exit 1
fi

# --- 3. Конвертуємо снапшот у формат YOLO ---
echo "Конвертуємо снапшот #$EXPORT_ID у формат YOLO..."
curl -s -X POST "$LS_URL/api/projects/$PROJECT_ID/exports/$EXPORT_ID/convert" \
  -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"export_type":"YOLO"}' > /dev/null

# --- 4. Завантажуємо архів з мітками (з кількома спробами, конвертація фонова) ---
echo "Завантажуємо YOLO-архів..."
rm -rf "$OUTPUT_DIR"; mkdir -p "$OUTPUT_DIR"
TMP_ZIP=$(mktemp)
for attempt in 1 2 3 4 5; do
  HTTP_CODE=$(curl -s -w "%{http_code}" -H "$AUTH" \
    "$LS_URL/api/projects/$PROJECT_ID/exports/$EXPORT_ID/download?exportType=YOLO" \
    -o "$TMP_ZIP")
  if [ "$HTTP_CODE" = "200" ] && unzip -t "$TMP_ZIP" >/dev/null 2>&1; then
    break
  fi
  echo "  спроба $attempt: ще не готово (HTTP $HTTP_CODE), чекаємо..."
  sleep 2
done
if ! unzip -t "$TMP_ZIP" >/dev/null 2>&1; then
  echo "Помилка: не вдалося завантажити коректний архів."; cat "$TMP_ZIP"; echo; exit 1
fi
unzip -o -q "$TMP_ZIP" -d "$OUTPUT_DIR"
rm -f "$TMP_ZIP"

# --- 5. Лишаємо лише розмічені завдання (порожня мітка = без анотацій) ---
labeled=0
for label in "$OUTPUT_DIR"/labels/*.txt; do
  [ -e "$label" ] || continue
  if [ ! -s "$label" ]; then
    rm -f "$label"
  else
    labeled=$((labeled + 1))
  fi
done

# --- 6. Дотягуємо зображення (якщо не вимкнено через WITH_IMAGES=false) ---
# Джерело визначаємо автоматично: спершу шукаємо в S3-бакеті, а якщо там немає
# (картинку завантажили в Label Studio вручну) — беремо з локального сховища LS.
if [ "$WITH_IMAGES" = "true" ]; then
  echo "Збираємо зображення для розмічених завдань..."
  mkdir -p "$OUTPUT_DIR/images"
  missing=0
  for label in "$OUTPUT_DIR"/labels/*.txt; do
    [ -e "$label" ] || continue
    base=$(basename "$label" .txt)   # напр. a94b5dec__6
    orig="${base#*__}"               # оригінальне імʼя після "__" -> 6
    dst="$OUTPUT_DIR/images/${base}.${IMG_EXT}"
    if aws --profile "$AWS_PROFILE_NAME" s3 cp "s3://$SOURCE_BUCKET/${orig}.${IMG_EXT}" "$dst" >/dev/null 2>&1; then
      echo "  ✅ images/${base}.${IMG_EXT}  (з S3)"
    elif curl -s -f -H "$AUTH" "$LS_URL/data/upload/$PROJECT_ID/${orig}.${IMG_EXT}" -o "$dst"; then
      echo "  ✅ images/${base}.${IMG_EXT}  (локальний аплоад)"
    else
      echo "  ⚠️  не знайдено зображення для ${base} ні в S3, ні локально"
      rm -f "$dst"
      missing=$((missing + 1))
    fi
  done
  echo "Готово. Датасет у теці '$OUTPUT_DIR/' (images/ + labels/): розмічених — $labeled."
  [ "$missing" -gt 0 ] && echo "Увага: для $missing завдань зображення не знайдено (див. вище)."
else
  echo "Готово. Датасет у теці '$OUTPUT_DIR/' (тільки labels/, без зображень): розмічених — $labeled."
fi
