# Тренування моделей та трекінг експериментів

У цій лекції ми навчаємо модель на **Ray-кластері** (локальному на Kubernetes
через KubeRay або в AWS), інтегруємо процес навчання з трекером експериментів
**Weights & Biases** і зберігаємо версії моделей у реєстрі. Окремо розглядаємо
автомасштабування воркерів (scale-from-zero) та моніторинг кластера.

## Найпростіший приклад: лінійна регресія + трекінг у W&B (локально)

Перш ніж переходити до Ray і YOLO, найпростіший кейс «навчити модель і побачити
дані тренування у Weights & Biases» — лінійна регресія (прогноз ціни авто за роком)
у каталозі `lr/`. Потрібен лише акаунт W&B і Python — кластер НЕ потрібен.

```bash
cd lr
cp .env.example .env          # впишіть свій WANDB_API_KEY (https://wandb.ai/authorize)
pip install -r requirements.txt
python train.py
```

`train.py` логує у W&B криву `loss` по епохах (`wandb.log`), стежить за параметрами
моделі (`wandb.watch`), наприкінці зберігає `linear_regression_model.pth` і
завантажує його як **артефакт**. У дашборді W&B (проєкт `car_price_prediction`,
запуск `linear_regression`) одразу видно графік навчання і збережений артефакт.

> **Звʼязок із модулем інференсу:** щоб цю модель забрав `4-Inference`, артефакт
> треба просунути у **W&B Model Registry** під назвою `linear_regression` — саме
> його тягне `4-Inference/FastAPI_Docker/download_model.py`
> (`model-registry/linear_regression:latest`).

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

## Тренування моделі на Ray кластері (GPU, AWS)

Усі команди нижче виконуються з директорії `yolo-gpu/`. Залежності на вузлах
AWS-кластера ставляться один раз при його підйомі (`setup_commands` у
`ray-aws/cluster-config-aws.yaml`) — це AWS-аналог «запеченого образу», тож
кожне завдання їх більше не встановлює.

Подання тренування відбувається через **Ray Jobs API** (а не Ray Client):
драйвер працює НА кластері, тож логи видно у вкладці **Jobs** дашборду, а саме
тренування — це `@ray.remote(num_gpus=1)`-задача (видно у вкладці **Tasks**).

Спочатку прокидаємо дашборд head-вузла на локальний порт 8265:
```bash
ray dashboard ray-aws/cluster-config-aws.yaml   # тримає тунель http://localhost:8265
```
В іншому терміналі подаємо завдання (з директорії `yolo-gpu/`):
```bash
cd yolo-gpu
python submit_job.py
# або з прямою адресою дашборду:
# RAY_DASHBOARD=http://<RAY_HEAD_IP>:8265 python submit_job.py
```
Параметри тренування задаються у `yolo-gpu/config.yaml` (модель, датасет,
epochs/batch/imgsz, `device: "0"` — GPU). Логи дивимось у дашборді або через
`ray job logs <job_id> --address http://localhost:8265`.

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
2. **Збере локальний образ воркера** `ray-worker:2.55.1-py310-yolo` із «запеченими»
   залежностями (torch+cpu, ultralytics, opencv, ваги yolov8n.pt, датасет coco8)
   і завантажить його в обидві ноди kind (`docker/build-local.sh`)
3. Встановить стек моніторингу (Prometheus + Grafana) через Helm
4. Встановить KubeRay operator через Helm
5. Розгорне Ray кластер на запеченому образі з налаштованими параметрами
6. Імпортує Ray-дашборди в Grafana та налаштує port-forwarding

> **Навіщо запечений образ:** інакше воркер на кожному холодному старті ставив би
> torch/ultralytics через `pip` (~15-20 хв і нестабільно). З образом тренування
> стартує за секунди, а scale-from-zero лишається.
>
> Перший `setup_cluster.sh` довгий (~20-30 хв): одноразова збірка образу + його
> завантаження в kind (~3.6 GB). Далі шари кешуються, а самі тренування — швидкі.
> Docker Desktop варто виділити щонайменше **6 CPU / 10-12 GB RAM** і достатньо
> диску під образ; head-поду треба ≥2 CPU, інакше Ray GCS впирається в throttling.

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

### Найпростіше тренування на кластері (lr)

Найшвидший спосіб запустити РЕАЛЬНЕ тренування на кластері — подати простий скрипт
`lr/train.py` як Ray Job (без `@ray.remote` і без обгорток). torch і wandb уже є в
образі воркера, тож додатково нічого ставити не треба:

```bash
cd lr
export WANDB_API_KEY=...   # з https://wandb.ai/authorize
ray job submit --address http://localhost:8265 \
  --working-dir . \
  --runtime-env-json "{\"env_vars\":{\"WANDB_API_KEY\":\"$WANDB_API_KEY\"},\"excludes\":[\"wandb\",\"*.pth\"]}" \
  -- python train.py
```

Драйвер (простий скрипт) виконується на кластері, тож логи тренування видно у
вкладці **Jobs** дашборду (http://localhost:8265). Це найпростіший приклад Jobs API;
складніший — тренування YOLO нижче (`@ray.remote`, autoscaling, GPU).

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
на автоматично піднятих воркер-подах (а не на head). Образ уже завантажено в ноди
під час `setup_cluster.sh`, тож воркери піднімаються швидко (без скачування) —
затримка лише на старт пода (~до хвилини) і гасіння назад після простою.

### Навчання моделі на KubeRay використовуючи CPU

Тренування подаємо через **Ray Jobs API** (port-forward `http://localhost:8265`
налаштовує `setup_cluster.sh`). Драйвер працює НА кластері, а саме тренування —
це `@ray.remote`-задача `train_on_worker`, тож:
- логи видно у вкладці **Jobs** дашборду (а не лише в терміналі);
- задача видно у вкладці **Tasks**.

Залежності вже запечені в образ воркера, тож `pip install` на воркері не
виконується — тренування стартує за секунди. Локально потрібен лише
встановлений `ray` (з кроку «Встановлення Ray» вище), повний `requirements.txt`
ставити не треба — він призначений для образу.

```bash
cd yolo-cpu
python submit_job.py
# статус/логи за потреби:
# ray job logs <job_id> --address http://localhost:8265
```

> Якщо змінювали `yolo-cpu/requirements.txt`, перезберіть образ:
> `bash k8s/docker/build-local.sh` (збірка + `kind load`).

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
