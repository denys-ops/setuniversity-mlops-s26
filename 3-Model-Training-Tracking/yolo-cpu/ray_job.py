#!/usr/bin/env python3
"""
Скрипт завдання Ray для тренування YOLO.

Драйвер (цей скрипт) запускається через Ray Jobs API на head-вузлі, під'єднується
до кластера через ray.init() і запускає тренування як @ray.remote-ЗАДАЧУ. Завдяки
цьому:
  - задача видно у вкладці Tasks дашборду (Ray реально нею керує);
  - ресурсами (1 CPU) розпоряджається шедулер Ray, autoscaler підіймає воркер під неї.
Залежності ставляться ВСЕРЕДИНІ задачі — на тому воркері, де вона виконується.
"""

import os
import sys
import subprocess
from pathlib import Path

import ray

def install_system_dependencies():
    """Встановлює системні залежності, необхідні для OpenCV"""
    print("🔧 Installing system dependencies...")
    # Якщо libGL уже є в образі/воркері — нічого не ставимо (швидко).
    try:
        import ctypes.util
        if ctypes.util.find_library("GL"):
            print("✅ System dependencies already present, skipping apt")
            return True
    except Exception:
        pass
    try:
        # Перевіряємо, чи маємо доступ sudo та чи доступний apt
        result = subprocess.run(["which", "apt"], capture_output=True)
        if result.returncode != 0:
            print("⚠️  apt not found, skipping system dependencies")
            return True
        
        # Встановлюємо libgl1 та інші залежності OpenCV (стрімимо вивід у дашборд)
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
        return True  # Продовжуємо в будь-якому випадку

def install_requirements():
    """Встановлює Python вимоги на воркері"""
    print("📦 Installing Python requirements...")
    # Якщо ключові пакети вже імпортуються (воркер переиспользується або кеш
    # уже розгорнуто) — пропускаємо pip install і стартуємо тренування одразу.
    try:
        import ultralytics  # noqa: F401
        import torch  # noqa: F401
        import wandb  # noqa: F401
        print("✅ Python requirements already installed, skipping pip")
        return True
    except ImportError:
        pass
    # Стрімимо вивід pip у реальному часі, щоб прогрес було видно в дашборді
    # (вкладка Jobs) і в терміналі, а не дампом наприкінці.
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
    
    # Створюємо .env файл для скрипта тренування
    with open('.env', 'w') as f:
        f.write(f"WANDB_API_KEY={wandb_key or ''}")
    print("✅ Environment file created")
    return True

def run_yolo_training():
    """Запускає тренування YOLO на воркері"""
    print("🚀 Starting YOLO training...")
    try:
        # Для num_cpus=1 Ray виставив би OMP_NUM_THREADS=1 (тренування в 1 потік).
        # Явно даємо 2 потоки — компроміс між швидкістю і тим, щоб не насичувати
        # всі ядра вузла (логічний резерв лишається 1 CPU, але torch юзає 2 ядра).
        env = os.environ.copy()
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[var] = "2"
        # Запускаємо тренування з виводом в реальному часі
        process = subprocess.Popen(
            [sys.executable, "train_yolo.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
            env=env,
        )
        
        # Виводимо вивід в реальному часі
        for line in process.stdout:
            print(line.strip())
        
        process.wait()
        
        if process.returncode == 0:
            print("✅ Training completed successfully")
            return True
        else:
            print(f"❌ Training failed with return code: {process.returncode}")
            return False
            
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return False

@ray.remote(num_cpus=1)
def train_on_worker(env_vars):
    """Задача Ray: ставить залежності і тренує YOLO на воркері.

    Обгорнуто в @ray.remote — тож з'являється у вкладці Tasks дашборду, а
    розміщенням (1 CPU) і автоскейлінгом під неї керує сам Ray.
    """
    import socket
    print("=" * 50)
    print(f"🤖 Ray task train_on_worker @ {socket.gethostname()}")
    print("=" * 50)

    # Прокидаємо W&B-змінні на воркер (задача може їхати на іншу ноду, ніж драйвер)
    for key, value in (env_vars or {}).items():
        if value:
            os.environ[key] = value

    # Файли тренування доступні через runtime_env working_dir джоби
    print("📁 Files in working directory:")
    for file in sorted(Path('.').iterdir()):
        if file.is_file():
            print(f"  - {file.name}")

    print("\n🔧 Step 1: Installing system dependencies...")
    if not install_system_dependencies():
        return False

    print("\n🔧 Step 2: Installing Python requirements...")
    if not install_requirements():
        return False

    print("\n🔧 Step 3: Setting up environment...")
    if not setup_environment():
        return False

    print("\n🔧 Step 4: Running YOLO training...")
    return run_yolo_training()


def main():
    """Драйвер: під'єднується до кластера і запускає тренування як Ray-задачу."""
    print("=" * 50)
    print("🤖 Ray Job driver: YOLO Training")
    print("=" * 50)

    # Ми всередині Ray Job — ray.init() під'єднується до наявного кластера.
    ray.init()
    print(f"✅ Connected to Ray cluster. CPU={ray.cluster_resources().get('CPU', 0)}")

    # Збираємо W&B-змінні з оточення драйвера (їх задав runtime_env у submit_job.py)
    wandb_keys = ("WANDB_API_KEY", "WANDB_PROJECT", "WANDB_ENTITY", "WANDB_RUN_NAME")
    env_vars = {k: os.environ[k] for k in wandb_keys if os.environ.get(k)}

    print("🚀 Submitting training as a Ray task (@ray.remote, num_cpus=1)...")
    print("   (дивіться вкладку Tasks у дашборді http://localhost:8265)")
    ok = ray.get(train_on_worker.remote(env_vars))

    if not ok:
        print("❌ Training failed")
        sys.exit(1)
    print("🎉 All tasks completed successfully!")


if __name__ == "__main__":
    main()
