# Курс "Вступ до MLOps"

Практичний курс про інфраструктуру та operations повного циклу ML. Від класичного
MLOps (дані, тренування, інференс, моніторинг, CI/CD) до експлуатації LLM-, RAG- та
агентних систем.

## Зміст

### Частина 1. Класичний MLOps — повний цикл production ML

1. [**MLOps 101**](1-MLOps/Lecture.md) — вступ, життєвий цикл ML-системи, огляд курсу
2. [**Управління даними**](2-Data-Management/Lecture.md) — розмітка (Label Studio) та версіонування датасету (DVC / Oxen)
3. [**Тренування моделей та трекінг експериментів**](3-Model-Training-Tracking/Lecture.md) — Ray, Weights & Biases, реєстр моделей
4. **Інференс + Моніторинг + CI/CD**
   - [Інференс](4-Inference/Lecture.md) — FastAPI/Docker, Ray Serve, SageMaker
   - [Моніторинг](4-Monitoring/Lecture.md) — Prometheus, Grafana, Evidently

### Частина 2. GenAI Ops — експлуатація LLM, RAG та агентів

5. [**LLMOps**](5-LLMOps/Lecture.md) — адаптація, сервінг та оптимізація інференсу LLM
6. [**RAGOps**](6-RAGOps/Lecture.md) — RAG-системи, оцінювання та observability
7. [**AgentOps**](7-AgentOps/Lecture.md) — експлуатація AI-агентів

## Завдання

- [**Домашні роботи**](Homeworks/) — 6 практичних завдань за темами курсу:
  - [ДЗ-1. Робота з даними](Homeworks/HW1-Data-Management.md)
  - [ДЗ-2. Тренування + трекінг](Homeworks/HW2-Model-Training-Tracking.md)
  - [ДЗ-3. Інференс](Homeworks/HW3-Inference.md)
  - [ДЗ-4. Моніторинг](Homeworks/HW4-Monitoring.md)
  - [ДЗ-5. CI/CD](Homeworks/HW5-CICD.md)
  - [ДЗ-6. RAG / чат з LLM](Homeworks/HW6-RAG-LLM-Chat.md)
- [**Фінальний проєкт**](Course-Project/README.md) — повне AI-рішення через весь MLOps-цикл
- [**Дослідницька робота**](Research-Work/README.md) — дослідження одного інструмента MLOps/LLMOps

## Налаштування

Використання віртуального середовища Python
```
python -m venv .venv
source .venv/bin/activate
```

Використання віртуального середовища Python з певною версією
```
pyenv install 3.14
pyenv shell 3.14
python -m venv .venv
source .venv/bin/activate
```

Налаштування AWS
```
curl "https://awscli.amazonaws.com/AWSCLIV2.pkg" -o "AWSCLIV2.pkg"
sudo installer -pkg AWSCLIV2.pkg -target /
aws configure
pip install boto3
```
