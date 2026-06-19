# Тренування моделей та трекінг експериментів

У цій лекції ми навчаємо модель на **Ray-кластері** (локальному на Kubernetes
через KubeRay або в AWS), інтегруємо процес навчання з трекером експериментів
**Weights & Biases** і зберігаємо версії моделей у реєстрі. Окремо розглядаємо
автомасштабування воркерів (scale-from-zero) та моніторинг кластера.

## Необхідні налаштування
1. Акаунти у AWS, W&B
2. Розгорнутий Ray кластер 

### Розгортання Ray Cluster
Встановлення Ray
```bash
pyenv install 3.10
pyenv shell 3.10
python -m venv .venv
source .venv/bin/activate
pip install boto3
# Версія Ray має збігатися з кластером (образ rayproject/ray:2.55.1-py310)
pip install "ray[all]==2.55.1"
```
### AWS
Конфігурування кластера відбувається через файл `cluster-config.yaml`, який далі використовується для його запуску:
```bash
ray up -y ray-aws/cluster-config-aws.yaml
```
Зупинка кластера 
```bash
ray down ray-aws/cluster-config-aws.yaml
```
Приклад [ray-aws/cluster-config-aws.yaml](ray-aws/cluster-config-aws.yaml) для розгортання в AWS

Щоб знайти правильний імідж (AMI) для розгортання у потрібному регіоні:
```bash
aws ec2 describe-images --region us-east-2 --owners amazon \
  --filters 'Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) *' 'Name=state,Values=available' \
  --query 'reverse(sort_by(Images, &CreationDate))[:1].ImageId' --output text
```
> AMI прив'язаний до регіону: знайдений ID підставляємо у `ray-aws/cluster-config-aws.yaml`
> (поля `ImageId`) для того ж регіону, що й `--region` вище.

https://docs.amazonaws.cn/en_us/dlami/latest/devguide/what-is-dlami.html
https://docs.ray.io/en/latest/cluster/vms/references/ray-cluster-configuration.html
https://docs.ray.io/en/latest/cluster/vms/references/ray-cluster-cli.html

## Тренування моделі на Ray кластері

Усі команди нижче виконуються з директорії `yolo-gpu/`.

Спочатку перевіряємо роботу тренування локально
```bash
cd yolo-gpu
pip install -r requirements.txt
python train_yolo.py
```
Тепер перевіряємо, щоб працював запуск тренування на кластері з локального
середовища. Адресу Ray-кластера задаємо через `--ray-address` або змінну
`RAY_ADDRESS` (за замовчуванням — `http://localhost:8265`):
```bash
python run_ray_training.py --ray-address http://<RAY_HEAD_IP>:8265
```

Перевіряємо дані експерименту та створюємо нову версію моделі у W&B

## Створення локального Kubernetes кластеру

### Встановлення інструментів командного рядка
```bash
# Встановлення kubectl
brew install kubectl

# Встановлення kind для локального кластера Kubernetes
brew install kind

# Встановлення kustomize для управління YAML конфігураціями
brew install kustomize

# Встановлення helm для управління пакетами Kubernetes
brew install helm
```

### Встановлення Docker Desktop
Встановіть Docker Desktop з виділенням не менше 8GB пам'яті

### Рекомендовані інструменти 
Для зручної взаємодії з кластером можна встановити візуальний інструмент:
https://k8slens.dev/

## Розгортання локального K8s та Ray кластеру

### Підготовка

У директорії `3-Model-Training-Tracking/k8s/` вже підготовлені всі необхідні конфігураційні файли:

- `kind/kind-config.yaml` - конфігурація локального Kubernetes кластера
- `ray-cluster-values.yaml` - параметри Ray кластера для Helm
- `setup_cluster.sh` - автоматичний скрипт розгортання

### Розгортання кластера

```bash
# Перейдіть у директорію з конфігураціями
cd 3-Model-Training-Tracking/k8s/

# Зробіть скрипт виконуваним
chmod +x setup_cluster.sh

# Запустіть автоматичне розгортання
./setup_cluster.sh
```

Скрипт виконає наступні дії:
1. Створить Kind кластер
2. Встановить стек моніторингу (Prometheus + Grafana) через Helm
3. Встановить KubeRay operator через Helm
4. Розгорне Ray кластер з налаштованими параметрами
5. Імпортує Ray-дашборди в Grafana та налаштує port-forwarding

> Перший запуск довгий: head-нода тягне образ Ray (~950 MB, кілька хвилин).
> Docker Desktop варто виділити щонайменше 6 CPU / 8 GB — head-поду потрібно
> ≥2 CPU, інакше Ray GCS впирається в throttling і под лишається NotReady.

### Перевірка роботи кластера

```bash
# Перевірте статус подів
kubectl get pods

# Перевірте статус Ray кластера
kubectl exec $(kubectl get pod -l ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}') -- ray status

# Відкрийте Ray Dashboard у браузері
http://localhost:8265
```

### Доступні сервіси

Після успішного розгортання будуть доступні:

- **Ray Dashboard**: http://localhost:8265 - веб-інтерфейс для моніторингу кластера
- **Ray Client**: `ray://localhost:10001` - endpoint для підключення Python клієнта
- **Ray Serve**: http://localhost:8000 - endpoint для розгортання моделей

### Запуск тестової задачі

```bash
# Через Ray Jobs API
ray job submit --address http://localhost:8265 -- python -c "import ray; ray.init(); print(ray.cluster_resources())"

# Або через Python клієнт
python -c "
import ray
ray.init('ray://localhost:10001')
print('Ray cluster resources:', ray.cluster_resources())
ray.shutdown()
"
```

### Демонстрація автомасштабування (scale-from-zero)

Кластер стартує з 0 воркерів (`worker.minReplicas: 0`), а head має `num-cpus: 0`.
Коли надсилаємо задачі, що потребують CPU, autoscaler автоматично піднімає
worker-поди, а після простою гасить їх назад. Перевіряємо це скриптом
[k8s/autoscale_demo.py](k8s/autoscale_demo.py):

```bash
# В одному терміналі стежимо, як зʼявляються/зникають воркери
kubectl get pods -l ray.io/node-type=worker -w

# В іншому — запускаємо демо (потрібен ray-клієнт тієї ж версії, що й кластер)
python k8s/autoscale_demo.py
```

Скрипт надсилає кілька задач по 1 CPU; у виводі видно, що вони відпрацювали
на автоматично піднятих воркер-подах (а не на head). Перший запуск повільніший —
воркер-нода тягне образ Ray.

### Навчання моделі на KubeRay використовуючи CPU

Перед запуском має бути активним port-forward `ray://localhost:10001` (його
налаштовує `setup_cluster.sh`). Скрипт `submit_job.py` підключається до Ray
і запускає тренування YOLO на CPU:

```bash
cd yolo-cpu
pip install -r requirements.txt
python submit_job.py
```

### Управління кластером

```bash
# Зупинити port forwarding
pkill -f 'kubectl port-forward.*raycluster-kuberay-head-svc'

# Видалити Ray кластер
helm uninstall raycluster
helm uninstall kuberay-operator

# Повністю видалити Kind кластер
kind delete cluster --name ray-cluster

# Перезапустіть кластер з нуля
kind delete cluster --name ray-cluster
./setup_cluster.sh
```
