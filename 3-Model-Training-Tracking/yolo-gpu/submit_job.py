#!/usr/bin/env python3
"""
Подання завдання GPU-тренування YOLO через Ray Jobs API (AWS Ray-кластер).

ЧОМУ САМЕ Jobs API, а не Ray Client (ray.init("ray://...")):
  При підключенні через Ray Client драйвер (цей скрипт) працює на ВАШОМУ
  ноутбуці — на кластер їдуть лише задачі, і дашборд не бачить логів драйвера.
  Jobs API запускає драйвер НА кластері, тож його логи видно у вкладці Jobs
  дашборду.

ЯК ПІД'ЄДНАТИСЯ ДО AWS-КЛАСТЕРА (Ray VM cluster, піднятий через `ray up`):
  Прокиньте дашборд head-вузла на локальний порт:
      ray dashboard ../ray-aws/cluster-config-aws.yaml
  Це робить http://localhost:8265 доступним. Потім:
      python submit_job.py
  Або вкажіть прямий HTTP-адрес дашборду:
      RAY_DASHBOARD=http://<head-public-ip>:8265 python submit_job.py
"""

import os
import yaml
from datetime import datetime

from ray.job_submission import JobSubmissionClient

# Завантажуємо .env (WANDB_*)
try:
    from dotenv import load_dotenv
    load_dotenv()
    print("✅ Loaded environment variables from .env")
except ImportError:
    print("⚠️  python-dotenv not installed. Install with: pip install python-dotenv")
except Exception as e:
    print(f"⚠️  Could not load .env file: {e}")

# Адреса ДАШБОРДУ (HTTP). За замовчуванням локальний порт від `ray dashboard`.
DASHBOARD_ADDRESS = os.getenv("RAY_DASHBOARD", "http://localhost:8265")
# Директорія зі скриптами тренування — її повністю завантажуємо на кластер.
WORKING_DIR = os.path.dirname(os.path.abspath(__file__))


def load_config(config_path):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def main():
    print("🚀 Ray Jobs API submission for YOLO GPU Training")
    print("=" * 40)

    # Динамічна назва запуску W&B
    config = load_config(os.path.join(WORKING_DIR, "config.yaml"))
    base_run_name = config.get("run_name", "yolo-gpu-ray-training")
    run_name = f"{base_run_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    # Збираємо змінні середовища (лише непорожні)
    wandb_env = {
        "WANDB_API_KEY": os.getenv("WANDB_API_KEY"),
        "WANDB_PROJECT": os.getenv("WANDB_PROJECT"),
        "WANDB_ENTITY": os.getenv("WANDB_ENTITY"),
    }
    print("🔑 W&B Environment Variables:")
    for key, value in wandb_env.items():
        print(f"   {'✅' if value else '⚠️ '} {key} {'is set' if value else 'not set'}")
    if not wandb_env["WANDB_API_KEY"]:
        print("\n⚠️  WANDB_API_KEY is required! export WANDB_API_KEY=... (https://wandb.ai/authorize)")

    env_vars = {k: v for k, v in wandb_env.items() if v}
    env_vars["WANDB_RUN_NAME"] = run_name

    # Підключаємось до дашборду й подаємо завдання
    try:
        client = JobSubmissionClient(DASHBOARD_ADDRESS)
    except Exception as e:
        print(f"❌ Cannot reach Ray dashboard at {DASHBOARD_ADDRESS}: {e}")
        print("   Підніміть тунель: ray dashboard ../ray-aws/cluster-config-aws.yaml")
        return

    print(f"🏃 Run name: {run_name}")
    print("🚀 Submitting job (entrypoint: python ray_job.py)...")

    job_id = client.submit_job(
        entrypoint="python ray_job.py",
        runtime_env={
            # working_dir завантажує train_yolo.py / config.yaml / requirements.txt /
            # ray_job.py на кластер. runtime_env джоби успадковують і її @ray.remote
            # задачі, тож файли доступні і на GPU-воркері, де піде тренування.
            "working_dir": WORKING_DIR,
            "env_vars": env_vars,
            # Не тягнемо зайве у пакет working_dir (ліміт 500 MiB). .env НЕ вантажимо —
            # ключ і так передається через env_vars, а на воркері .env пересоздає ray_job.
            "excludes": [".venv", "venv", "wandb", "runs", "*.pt", "__pycache__", "*.pyc", ".env", ".env.example"],
        },
        # metadata — довільні пари для трекінгу; видно в дашборді та list_jobs().
        metadata={"run_name": run_name, "project": wandb_env.get("WANDB_PROJECT") or "", "device": "gpu"},
        # entrypoint_* НЕ задаємо: драйвер легкий (ray.init() + диспетч), хай їде на
        # head. GPU запитує сама @ray.remote-задача train_on_worker (num_gpus=1),
        # під яку Ray виділяє GPU-воркер.
    )

    # Завдання подано — драйвер працює НА кластері. Логи дивимось у дашборді (Jobs).
    print(f"✅ Submitted job: {job_id}")
    print(f"🌐 Логи дивіться у дашборді: {DASHBOARD_ADDRESS}/#/jobs/{job_id}")
    print(f"   (статус у CLI за потреби: ray job status {job_id} --address {DASHBOARD_ADDRESS})")


if __name__ == "__main__":
    main()
