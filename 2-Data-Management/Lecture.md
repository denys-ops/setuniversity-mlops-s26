# Управління даними

У цій лекції ми будуємо повний шлях роботи з даними для ML: від розмітки до
версіонування датасету. Розгортаємо локально **Label Studio** для розмітки,
**SeaweedFS** (S3-сумісне сховище) для зберігання даних, і налаштовуємо
**версіонування датасету** двома способами — через **DVC** та **Oxen**.

## Локальний запуск Label Studio

```bash
docker compose up -d
```

### Налаштування SeaweedFS

SeaweedFS — це S3-сумісне об'єктне сховище. Воно надає кілька веб-інтерфейсів:

- **Admin UI** (керування бакетами, S3-користувачами, ключами): http://localhost:23646/
- **Filer UI** (файловий браузер по бакетах): http://localhost:8888/
- **Master UI** (стан кластера, томи): http://localhost:9333/

**S3 API:** http://localhost:8333
- **Access Key:** s3admin
- **Secret Key:** s3secret-changeme

> Облікові дані задано у файлі `docker/config/s3.json`.

Створіть три бакети:
- `cars-dataset` — для зберігання вихідних даних (зображення)
- `cars-labeled-dataset` — для зберігання розмічених даних від Label Studio
- `cars-dvc-storage` — для зберігання версіонованих даних через DVC

Найпростіше створити бакети через AWS CLI (SeaweedFS повністю S3-сумісний).

Спочатку один раз додаємо окремий AWS-профіль `mlops-set-local` для локального сховища
(потребує AWS CLI v2.13+, бо `endpoint_url` задається прямо в профілі):

```bash
aws configure set profile.mlops-set-local.region us-east-1
aws configure set profile.mlops-set-local.endpoint_url http://localhost:8333
aws configure set aws_access_key_id s3admin --profile mlops-set-local
aws configure set aws_secret_access_key s3secret-changeme --profile mlops-set-local
```

Далі працюємо просто через `--profile mlops-set-local` (endpoint береться з профілю):

```bash
# Створюємо бакети
aws --profile mlops-set-local s3 mb s3://cars-dataset
aws --profile mlops-set-local s3 mb s3://cars-labeled-dataset
aws --profile mlops-set-local s3 mb s3://cars-dvc-storage

# Перевіряємо список бакетів
aws --profile mlops-set-local s3 ls
```

Створені бакети також видно у Filer UI (http://localhost:8888/buckets/) та в Admin UI.

### Налаштування Label Studio

**Label Studio:** http://localhost:8080/

1. Реєструємо акаунт
2. Створюємо проєкт
   - Обираємо тип: Object Detection with Bounding Boxes

3. Налаштовуємо проєкт
   - Обираємо Cloud Storage
   - Налаштовуємо Source Cloud Storage (бакет `cars-dataset`) та Target Cloud
     Storage (бакет `cars-labeled-dataset`):
     - Storage Type: AWS S3
     - S3 Endpoint: http://seaweedfs:8333 (звертаємось до SeaweedFS за іменем
       сервісу в Docker-мережі, а не localhost)
     - Access Key ID: s3admin
     - Secret Access Key: s3secret-changeme
     - Опція "Treat every bucket object as a source file" - щоб кожен файл був завданням
     - Вимикаємо pre-signed URLs - для проксювання зображень на фронт

4. Завантажуємо зображення
5. Виконуємо демо розмітки
6. Показуємо приклад для розмітки питання-відповідь

#### Локальне завантаження vs робота через S3

Важливо розуміти різницю між двома способами додавання зображень — від цього
залежить, який шлях до картинки опиниться в анотації.

**Якщо завантажуємо картинку напряму в Label Studio** (Import / drag-and-drop):
- файл зберігається **локально всередині Label Studio**, а не в S3;
- LS додає випадковий префікс до імені (наприклад `9.png` → `056cc710-9.png`);
- у завданні шлях локальний, і в анотації буде:
  ```json
  "data": { "image": "/data/upload/1/056cc710-9.png" },
  "file_upload": 1
  ```
- картинка доступна за адресою `http://localhost:8080/data/upload/1/056cc710-9.png`
  (а фізично — у томі Label Studio: `/label-studio/data/media/upload/...`);
- у Target Storage експортується **тільки JSON-анотація**, саме зображення в S3
  не потрапляє.

**Якщо працюємо через Source Cloud Storage** (бакет `cars-dataset`):
- зображення лишаються в S3, завдання лише посилається на оригінал;
- імʼя файлу не змінюється, і в анотації одразу правильний S3-шлях:
  ```json
  "data": { "image": "s3://cars-dataset/6.png" },
  "file_upload": null
  ```
- лінія даних «оригінал → анотація» цілісна — це і є правильний підхід для MLOps.

### Експорт даних

1. Експорт датасету (через UI: Export → формат YOLO)
2. Автоматизація експорту через API:
   - Створюємо **Personal Access Token**: Account & Settings → Personal Access Token.
   - Запускаємо скрипт `export_yolo.sh`:

```bash
export LS_TOKEN=<ваш Personal Access Token>
./export_yolo.sh 1

# Лише розмітка, без завантаження зображень:
./export_yolo.sh 1 --no-images
```

Скрипт використовує сучасний snapshot-API експорту Label Studio
(create → convert → download) і збирає готовий датасет у теці `dataset/`:

```
dataset/
├── images/        # оригінали зображень (дотягуються з бакета cars-dataset)
├── labels/        # розмітка у форматі YOLO (.txt)
├── classes.txt    # список класів
└── notes.json     # метадані експорту
```


## Версіювання даних

Версіонуємо датасет (теку `dataset/`, отриману на кроці експорту) в окремому
git-репозиторії за допомогою DVC:
https://github.com/dmytro-spodarets/cars-dataset

Усі команди нижче виконуються в корені цього репозиторію.

### Встановлення та налаштування DVC

```bash
# Встановлюємо DVC з підтримкою S3
pip install 'dvc[s3]'

# Ініціалізуємо DVC (виконується в корені git-репозиторію датасету)
dvc init

# Налаштовуємо віддалене сховище (бакет cars-dvc-storage у SeaweedFS)
dvc remote add -d storage s3://cars-dvc-storage
dvc remote modify storage endpointurl http://localhost:8333

# Креди беремо з раніше створеного AWS-профілю mlops-set-local
dvc remote modify storage profile mlops-set-local

# Фіксуємо конфігурацію DVC в Git
git add .dvc .gitignore
git commit -m "Ініціалізація DVC та налаштування сховища"
```

### Робота з версіями даних

```bash
# Додаємо дані в DVC (тека dataset/ — це YOLO-експорт з попереднього кроку)
dvc add dataset

# Перевіряємо створені файли
cat dataset.dvc
cat .gitignore

# Додаємо файли в Git, комітимо й позначаємо версію тегом
git add dataset.dvc .gitignore
git commit -m "Додано датасет v1"
git tag v1

# Відправляємо дані у віддалене сховище
dvc push
dvc status
```

### Оновлення даних

```bash
# Робимо ще розмітку та повторно експортуємо дані (./export_yolo.sh)

# Перевіряємо статус
dvc status

# Дивимось що саме змінилось
dvc diff

# Додаємо оновлені дані в DVC
dvc add dataset

# Комітимо й позначаємо нову версію тегом
git add dataset.dvc
git commit -m "Оновлено датасет v2"
git tag v2

# Відправляємо дані у віддалене сховище
dvc push
dvc status
```

### Відновлення попередніх версій

```bash
# Дивимось історію версій
git log --oneline
git tag

# Відновлюємо попередню версію даних за тегом
git checkout v1
dvc checkout

# Повертаємось до актуальної версії
git checkout main
dvc checkout
```

### Клонування та відновлення даних

```bash
# Клонуємо репозиторій з датасетом
git clone https://github.com/dmytro-spodarets/cars-dataset
cd cars-dataset

# Конфіг ремоуту (endpointurl + профіль) уже в .dvc/config, тож окремо
# нічого налаштовувати не треба. Потрібен лише локальний AWS-профіль
# mlops-set-local (див. розділ про SeaweedFS).

# Отримуємо дані з віддаленого сховища
dvc pull
```

## Версіювання даних з Oxen (альтернатива DVC)

Той самий флоу версіювання датасету (теки `dataset/` з кроку експорту), але
через [Oxen](https://docs.oxen.ai/) — окрему git-подібну систему контролю
версій для великих ML-датасетів.

На відміну від DVC, Oxen — **самостійна** система: у неї власний репозиторій
(тека `.oxen/`), власні коміти й власний сервер. Вона не працює поверх Git і
не зберігає дані в S3 — роль віддаленого сховища грає `oxen-server`, який ми
вже підняли локально в `docker-compose` (порт `:3010`, без автентифікації).

Усі команди нижче виконуються в корені локальної теки датасету.

### Встановлення та налаштування Oxen

Сам **сервер** (`oxen-server`, тобто віддалене сховище) ми вже підняли в
`docker-compose` на порту `:3010`. Тут ставимо лише **клієнт** — CLI `oxen`,
яким на хості виконуються `init`/`add`/`commit`/`push` (так само, як DVC-клієнт
ставиться локально, а SeaweedFS працює в Docker).

```bash
# Встановлюємо клієнт Oxen (macOS)
brew install oxen

# Налаштовуємо особистість (потрібно для комітів)
oxen config --name "Dmytro Sodarets" --email "you@example.com"

# Створюємо віддалений репозиторій на нашому локальному oxen-server
oxen create-remote --name mlops/cars-dataset --host localhost:3010 --scheme http

# Ініціалізуємо Oxen у корені теки датасету
oxen init

# Прив'язуємо віддалене сховище (наш oxen-server)
oxen config --set-remote origin http://localhost:3010/mlops/cars-dataset
```

### Робота з версіями даних

```bash
# Додаємо дані в Oxen (тека dataset/ — це YOLO-експорт з попереднього кроку)
oxen add dataset

# Перевіряємо, що саме застейджено
oxen status

# Комітимо першу версію датасету
oxen commit -m "Додано датасет v1"

# Позначаємо версію. У Oxen немає тегів, тож роль мітки версії грає гілка:
# створюємо гілку v1 на поточному коміті й повертаємось на main.
oxen checkout -b v1
oxen checkout main

# Відправляємо дані та мітку у віддалене сховище
oxen push origin main
oxen push origin v1
```

### Оновлення даних

```bash
# Робимо ще розмітку та повторно експортуємо дані (./export_yolo.sh)

# Перевіряємо статус
oxen status

# Дивимось що саме змінилось (без аргументів — усі зміни робочої копії;
# або обмежуємо шляхом: oxen diff -- dataset)
oxen diff

# Додаємо оновлені дані в Oxen і комітимо
oxen add dataset
oxen commit -m "Оновлено датасет v2"

# Позначаємо нову версію гілкою та пушимо
oxen checkout -b v2
oxen checkout main
oxen push origin main
oxen push origin v2
```

### Відновлення попередніх версій

```bash
# Дивимось історію версій та наявні мітки-гілки
oxen log
oxen branch

# Відновлюємо попередню версію даних за міткою-гілкою
oxen checkout v1

# Повертаємось до актуальної версії
oxen checkout main
```

### Клонування та відновлення даних

```bash
# Клонуємо репозиторій з датасетом (дані гілки main підтягуються одразу)
oxen clone http://localhost:3010/mlops/cars-dataset
cd cars-dataset

# За потреби — підтягнути оновлення з конкретної гілки
oxen pull origin main
```

Після свіжого клону локально є лише гілка `main`, а мітки версій (`v1`, `v2`)
існують як віддалені гілки. Щоб відновити конкретну версію, спершу робимо
`oxen fetch`, а потім перемикаємось на потрібну мітку:

```bash
# Підтягуємо інформацію про всі гілки-мітки з сервера
oxen fetch

# Відновлюємо потрібну версію датасету
oxen checkout v1

# Повертаємось до актуальної версії
oxen checkout main
```
