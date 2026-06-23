#!/usr/bin/env python3
"""
Демонстрація ПРЯМОГО підключення до Ray кластера через Ray Client.

Це навмисно простий приклад на Ray Client (ray://) для інтерактивного показу
@ray.remote. Для реального тренування використовуємо Ray Jobs API (див.
yolo-cpu/submit_job.py) — там драйвер працює на кластері й логи видно в дашборді.

Запуск (потрібен port-forward ray://localhost:10001 із setup_cluster.sh):
    python direct_ray_demo.py
"""

import os
import ray
import time
import random

print("🚀 Демонстрація прямого підключення до Ray кластера")

# Підключаємося до Ray кластера через Ray Client (адресу можна перевизначити RAY_ADDRESS)
print("📡 Підключення до Ray кластера...")
ray.init(address=os.getenv("RAY_ADDRESS", "ray://localhost:10001"))

print(f"✅ Підключено до кластера: {ray.cluster_resources()}")

# Визначаємо просту remote функцію
@ray.remote
def compute_task(x):
    """Проста обчислювальна задача"""
    time.sleep(random.uniform(1, 3))  # Симулюємо роботу
    result = x * x + random.randint(1, 100)
    print(f"🔢 Обчислено: {x} -> {result}")
    return result

# Запускаємо кілька задач
print("🎯 Запуск задач...")
futures = [compute_task.remote(i) for i in range(5)]

# Отримуємо результати
print("⏳ Очікування результатів...")
results = ray.get(futures)

print(f"✨ Результати: {results}")
print("🎉 Демонстрація завершена!")

ray.shutdown() 
