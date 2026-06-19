#!/usr/bin/env python3
"""
Демонстрація автомасштабування Ray (scale-from-zero).

Кластер стартує з 0 воркерів (worker.minReplicas: 0). Коли ми надсилаємо
задачі, що потребують CPU, яких на head немає (head має num-cpus: 0),
у Ray зʼявляється відкладений запит ресурсів — і сайдкар-autoscaler
автоматично піднімає worker-поди. Через idleTimeoutSeconds простою
воркери гасяться назад до нуля.

Запуск (потрібен активний port-forward ray://localhost:10001 із setup_cluster.sh):
    python autoscale_demo.py

Паралельно дивіться, як зʼявляються воркери:
    kubectl get pods -l ray.io/node-type=worker -w
"""

import os
import socket
import time

import ray

# Адреса кластера (port-forward із setup_cluster.sh). Можна перевизначити через RAY_ADDRESS.
RAY_ADDRESS = os.getenv("RAY_ADDRESS", "ray://localhost:10001")

# Скільки паралельних задач запустити — стільки воркерів спробує підняти autoscaler
NUM_TASKS = int(os.getenv("NUM_TASKS", "3"))


@ray.remote(num_cpus=1)
def busy_task(i: int, hold_seconds: int = 60) -> str:
    """Займає 1 CPU на hold_seconds — щоб встигнути побачити масштабування."""
    host = socket.gethostname()
    print(f"  ▶️  задача {i} стартувала на поді {host}")
    time.sleep(hold_seconds)
    return host


def main() -> None:
    print(f"🔌 Підключаємось до Ray: {RAY_ADDRESS}")
    ray.init(address=RAY_ADDRESS)

    # Ресурси ДО масштабування (воркерів ще немає -> майже нуль CPU)
    print(f"📊 CPU у кластері ДО навантаження: {ray.cluster_resources().get('CPU', 0)}")

    print(f"🚀 Надсилаємо {NUM_TASKS} задач по 1 CPU — autoscaler має підняти воркери")
    print("   (паралельно: kubectl get pods -l ray.io/node-type=worker -w)")
    refs = [busy_task.remote(i) for i in range(NUM_TASKS)]

    # Поки задачі виконуються — autoscaler піднімає воркери під попит
    results = ray.get(refs)

    # Показуємо, на яких саме подах відпрацювали задачі
    print("✅ Усі задачі завершено. Поди-виконавці:")
    for i, host in enumerate(results):
        print(f"   задача {i} -> {host}")

    unique_pods = sorted(set(results))
    print(f"🧮 Задіяно унікальних воркер-подів: {len(unique_pods)}")
    print("⌛ Через ~idleTimeoutSeconds простою воркери погасяться назад до нуля.")

    ray.shutdown()


if __name__ == "__main__":
    main()
