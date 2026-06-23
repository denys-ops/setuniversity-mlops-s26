#!/bin/bash
# Збирає локальний образ воркера із «запеченими» залежностями тренування
# (torch+cpu / ultralytics / opencv + ваги yolov8n.pt і датасет coco8) і вантажить
# його напряму в kind-кластер. Реєстр НЕ потрібен — образ живе локально.
#
# Викликається автоматично з setup_cluster.sh; можна запустити й вручну:
#   ./docker/build-local.sh
set -e

IMAGE="ray-worker:2.55.1-py310-yolo"
KIND_CLUSTER="ray-cluster"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "📦 Готуємо контекст збірки (копіюємо requirements.txt у docker/)..."
cp "${SCRIPT_DIR}/../../yolo-cpu/requirements.txt" "${SCRIPT_DIR}/requirements.txt"
# прибираємо тимчасову копію навіть при помилці
trap 'rm -f "${SCRIPT_DIR}/requirements.txt"' EXIT

echo "🔨 Збираємо образ ${IMAGE} (перший раз ~5-10 хв, далі — з кешу шарів)..."
docker build -t "${IMAGE}" "${SCRIPT_DIR}"

echo "🚚 Вантажимо образ у kind-кластер '${KIND_CLUSTER}' (на head і worker вузли)..."
kind load docker-image "${IMAGE}" --name "${KIND_CLUSTER}"

echo "✅ Образ ${IMAGE} зібрано і завантажено у kind."
