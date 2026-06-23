# Офіційний multi-arch базовий образ Ray (amd64 + arm64)
FROM rayproject/ray:2.55.1-py310

USER root

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libgl1-mesa-dri \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libglu1-mesa \
    libxi6 \
    libxrandr2 \
    libxss1 \
    libxcursor1 \
    libxcomposite1 \
    libxdamage1 \
    libxfixes3 \
    libxinerama1 \
    libgtk-3-0 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN ldconfig

ENV OPENCV_IO_ENABLE_OPENEXR=0
ENV OPENCV_IO_ENABLE_JASPER=0
ENV QT_QPA_PLATFORM=offscreen
ENV MPLBACKEND=Agg

# Кеп потоків BLAS/torch на рівні образу (страховка поверх env у values),
# щоб тренування не насичувало всі ядра вузла.
ENV OMP_NUM_THREADS=2
ENV MKL_NUM_THREADS=2
ENV OPENBLAS_NUM_THREADS=2
ENV NUMEXPR_NUM_THREADS=2

USER 1000

# «Запікаємо» Python-залежності тренування в образ — щоб на воркері НЕ було
# багатохвилинного `pip install` (torch/ultralytics) при кожному холодному старті.
# requirements.txt копіює сюди docker/build-local.sh перед збіркою.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Закешовуємо ваги yolov8n.pt і датасет coco8 у образ для швидкості запуску.
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" || true
RUN python -c "from ultralytics.data.utils import check_det_dataset; check_det_dataset('coco8.yaml')" || true