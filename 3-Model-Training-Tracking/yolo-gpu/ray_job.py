#!/usr/bin/env python3
"""
Скрипт завдання Ray для тренування YOLO на GPU (AWS Ray-кластер).

Драйвер (цей скрипт) запускається через Ray Jobs API на head-вузлі, під'єднується
до кластера через ray.init() і запускає тренування як @ray.remote-ЗАДАЧУ з GPU.
Завдяки цьому:
  - задача видно у вкладці Tasks дашборду (Ray реально нею керує);
  - GPU (num_gpus=1) розподіляє шедулер Ray — задача їде на GPU-воркер
    (g4dn.xlarge), а autoscaler підіймає його за потреби.
Залежності на вузлах AWS-кластера ставляться один раз при підйомі ноди
(setup_commands у cluster-config-aws.yaml), тож тут pip/apt зазвичай пропускаються.
"""

import os
import sys
import subprocess
from pathlib import Path

import ray


def install_system_dependencies():
    """Встановлює системні залежності, необхідні для OpenCV (якщо їх ще немає)."""
    print("🔧 Checking system dependencies...")
    # Якщо libGL уже є (поставлено в setup_commands/AMI) — нічого не робимо.
    try:
        import ctypes.util
        if ctypes.util.find_library("GL"):
            print("✅ System dependencies already present, skipping apt")
            return True
    except Exception:
        pass
    try:
        result = subprocess.run(["which", "apt"], capture_output=True)
        if result.returncode != 0:
            print("⚠️  apt not found, skipping system dependencies")
            return True
        process = subprocess.Popen(
            "sudo apt update && sudo apt install -y libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1",
            shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            universal_newlines=True, bufsize=1,
        )
        for line in process.stdout:
            print(line.rstrip())
        process.wait()
        if process.returncode == 0:
            print("✅ System dependencies installed successfully")
        else:
            print("⚠️  apt returned non-zero, continuing anyway...")
        return True
    except Exception as e:
        print(f"⚠️  Error installing system dependencies: {e}")
        return True


def install_requirements():
    """Встановлює Python вимоги на воркері (якщо їх ще немає)."""
    print("📦 Checking Python requirements...")
    # На AWS-вузлах залежності вже стоять (setup_commands) — пропускаємо pip.
    try:
        import ultralytics  # noqa: F401
        import torch  # noqa: F401
        import wandb  # noqa: F401
        print("✅ Python requirements already installed, skipping pip")
        return True
    except ImportError:
        pass
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            universal_newlines=True, bufsize=1,
        )
        for line in process.stdout:
            print(line.rstrip())
        process.wait()
        if process.returncode == 0:
            print("✅ Python requirements installed successfully")
            return True
        print(f"❌ Failed to install Python requirements (code {process.returncode})")
        return False
    except Exception as e:
        print(f"❌ Failed to install Python requirements: {e}")
        return False


def setup_environment():
    """Налаштовує змінні середовища на воркері"""
    wandb_key = os.getenv('WANDB_API_KEY')
    if wandb_key:
        print("✅ WANDB_API_KEY found in environment")
    else:
        print("⚠️  WANDB_API_KEY not found - W&B logging may not work")
    with open('.env', 'w') as f:
        f.write(f"WANDB_API_KEY={wandb_key or ''}")
    print("✅ Environment file created")
    return True


def run_yolo_training():
    """Запускає тренування YOLO на воркері (GPU)"""
    print("🚀 Starting YOLO training...")
    try:
        process = subprocess.Popen(
            [sys.executable, "train_yolo.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )
        for line in process.stdout:
            print(line.strip())
        process.wait()
        if process.returncode == 0:
            print("✅ Training completed successfully")
            return True
        print(f"❌ Training failed with return code: {process.returncode}")
        return False
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return False


@ray.remote(num_gpus=1)
def train_on_worker(env_vars):
    """Задача Ray із GPU: ставить (за потреби) залежності і тренує YOLO на відеокарті.

    Обгорнуто в @ray.remote(num_gpus=1) — тож з'являється у вкладці Tasks дашборду,
    а розміщенням на GPU-воркері (і автоскейлінгом під нього) керує сам Ray.
    """
    import socket
    print("=" * 50)
    print(f"🤖 Ray GPU task train_on_worker @ {socket.gethostname()}")
    print("=" * 50)

    # Прокидаємо W&B-змінні на воркер
    for key, value in (env_vars or {}).items():
        if value:
            os.environ[key] = value

    # Діагностика GPU, який Ray виділив під цю задачу (CUDA_VISIBLE_DEVICES вже виставлено)
    try:
        import torch
        print(f"🖥️  CUDA available: {torch.cuda.is_available()} | "
              f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}")
        if torch.cuda.is_available():
            print(f"🖥️  GPU: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        print(f"⚠️  Could not query GPU: {e}")

    print("📁 Files in working directory:")
    for file in sorted(Path('.').iterdir()):
        if file.is_file():
            print(f"  - {file.name}")

    print("\n🔧 Step 1: System dependencies...")
    if not install_system_dependencies():
        return False

    print("\n🔧 Step 2: Python requirements...")
    if not install_requirements():
        return False

    print("\n🔧 Step 3: Environment...")
    if not setup_environment():
        return False

    print("\n🔧 Step 4: Running YOLO GPU training...")
    return run_yolo_training()


def main():
    """Драйвер: під'єднується до кластера і запускає GPU-тренування як Ray-задачу."""
    print("=" * 50)
    print("🤖 Ray Job driver: YOLO GPU Training")
    print("=" * 50)

    # Ми всередині Ray Job — ray.init() під'єднується до наявного кластера.
    ray.init()
    res = ray.cluster_resources()
    print(f"✅ Connected to Ray cluster. CPU={res.get('CPU', 0)} GPU={res.get('GPU', 0)}")

    wandb_keys = ("WANDB_API_KEY", "WANDB_PROJECT", "WANDB_ENTITY", "WANDB_RUN_NAME")
    env_vars = {k: os.environ[k] for k in wandb_keys if os.environ.get(k)}

    print("🚀 Submitting training as a Ray task (@ray.remote, num_gpus=1)...")
    print("   (дивіться вкладку Tasks у дашборді)")
    ok = ray.get(train_on_worker.remote(env_vars))

    if not ok:
        print("❌ Training failed")
        sys.exit(1)
    print("🎉 All tasks completed successfully!")


if __name__ == "__main__":
    main()
