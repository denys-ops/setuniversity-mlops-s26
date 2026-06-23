#!/usr/bin/env python3
"""
Скрипт тренування YOLOv8 на GPU з інтеграцією Weights & Biases.
Тренує модель на відеокарті (CUDA) з повним відстеженням W&B.
Параметри читаються з config.yaml (той самий формат, що в yolo-cpu).
"""

import os
import yaml
import wandb
from dotenv import load_dotenv
from ultralytics import YOLO
from ultralytics.utils import SETTINGS
import torch

# Вимикаємо авто-інтеграцію Ray Tune в ultralytics. На Ray-воркері ultralytics
# бачить встановлений ray і намагається `from ray import tune`, що тягне
# pyarrow/pandas під іншу версію numpy і падає з "numpy.dtype size changed".
# Для звичайного тренування Ray Tune не потрібен.
SETTINGS["raytune"] = False


def load_config(config_path="config.yaml"):
    """Завантажує конфігурацію з YAML файлу"""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def setup_wandb_environment():
    """Налаштовує середовище W&B та вмикає інтеграцію YOLO W&B"""
    load_dotenv()

    wandb_api_key = os.getenv('WANDB_API_KEY')
    if not wandb_api_key:
        print("Warning: WANDB_API_KEY not found in environment variables")
        return False

    try:
        wandb.login(key=wandb_api_key)
        print("✅ Successfully logged in to W&B")
        SETTINGS['wandb'] = True
        print("✅ W&B logging enabled in YOLO settings")
        return True
    except Exception as e:
        print(f"❌ Failed to setup W&B: {e}")
        return False


def train_model(config):
    """Тренує модель YOLOv8 на GPU з вбудованим відстеженням W&B"""

    # Перевизначаємо run_name змінною середовища, якщо встановлено
    run_name = os.getenv('WANDB_RUN_NAME', config['run_name'])

    print(f"🚀 Starting YOLOv8 training on device={config['device']}...")
    print(f"📊 W&B Project: {config['wandb_project']}")
    print(f"🏃 Run Name: {run_name}")

    model = YOLO(config['model'])

    train_args = {
        'data': config['data'],
        'epochs': config['epochs'],
        'batch': config['batch'],
        'imgsz': config['imgsz'],
        'device': config['device'],          # "0" -> GPU 0 (Ray виставив CUDA_VISIBLE_DEVICES)
        'workers': config['workers'],
        'optimizer': config['optimizer'],
        'lr0': config['lr0'],
        'momentum': config['momentum'],
        'weight_decay': config['weight_decay'],
        'save': config['save'],
        'save_period': config['save_period'],
        'project': config['wandb_project'],  # Назва проєкту W&B
        'name': run_name,                    # Назва запуску W&B (динамічна)
        'plots': True,
        'verbose': True
    }

    print(f"🔧 Training parameters: {train_args}")

    results = model.train(**train_args)

    print("✅ Training completed with built-in W&B logging!")

    return model, results


def main():
    """Головна функція тренування"""
    print("=" * 60)
    print("🤖 YOLOv8 GPU Training with W&B Integration")
    print("=" * 60)

    # Перевіряємо наявність GPU
    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        print(f"🖥️  CUDA available: {torch.cuda.get_device_name(0)} (devices={torch.cuda.device_count()})")
    else:
        # Це GPU-порт (config device "0", задача @ray.remote(num_gpus=1)). num_gpus=1 —
        # лише ЛОГІЧНИЙ облік Ray, не гарантія CUDA в рантаймі (CPU-збірка torch,
        # рассинхрон драйвера, AMI без GPU-драйвера). Якщо CUDA не видно — НЕ мовчимо
        # й не вчимо на CPU (інакше платний g4dn рахує на CPU і рапортує успіх).
        # Падаємо явно. Для локального CPU-прогону: ALLOW_CPU_FALLBACK=1.
        allow_cpu = os.getenv("ALLOW_CPU_FALLBACK", "").lower() in ("1", "true", "yes")
        if not allow_cpu:
            raise RuntimeError(
                "GPU-задача запущена, але CUDA недоступна — перериваю. "
                "Перевірте NVIDIA-драйвер на вузлі та CUDA-збірку torch. "
                "Для локального CPU-прогону встановіть ALLOW_CPU_FALLBACK=1."
            )
        print("⚠️  CUDA NOT available, але ALLOW_CPU_FALLBACK=1 — навчаю на CPU (повільно).")

    try:
        config = load_config()

        # На CPU потрапляємо лише при явному ALLOW_CPU_FALLBACK (див. вище).
        if not cuda_ok:
            config['device'] = 'cpu'

        if not setup_wandb_environment():
            print("⚠️  Continuing without W&B logging")

        model, results = train_model(config)

        final_run_name = os.getenv('WANDB_RUN_NAME', config['run_name'])

        print("✅ Training completed successfully!")
        print(f"📁 Results saved in: {config['wandb_project']}/{final_run_name}/")
        print(f"🌐 Check your W&B dashboard at: https://wandb.ai")

    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        raise


if __name__ == "__main__":
    main()
