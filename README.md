# Курс "Вступ до MLOps"

Практичний курс про інфраструктуру та operations повного циклу ML. Від класичного MLOps (дані, тренування, інференс, моніторинг, CI/CD) до експлуатації LLM-, RAG- та агентних систем.

## Зміст
### Частина 1. Класичний MLOps — повний цикл production ML
1. **MLOps 101** 
2. **Discovery + Data Labeling** 
3. **Data Versioning + Model Training + Experiment Tracking** 
4. **Inference + Monitoring + CI/CD**

### Частина 2. GenAI Ops — експлуатація LLM, RAG та агентів
5. **LLMOps** 
6. **RAGOps**
7. **AgentOps**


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