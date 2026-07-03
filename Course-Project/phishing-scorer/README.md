# Phishing-Obviousness Scorer — MLOps Course Project

Текстовий класифікатор «очевидності фішингу» для email. Вхід — текст листа;
вихід — каліброване `P(phish)` ∈ [0,1] як шкала «очевидності» (🟢 низький =
переконливий лист, 🔴 високий = явний фішинг). DL-ядро (DistilBERT, калібрація,
augmentation, ONNX) уже зроблено в капстоуні; цей репозиторій додає повний
MLOps-цикл (HW1–HW5 + фінальний проєкт).

> Одна задача проходить весь цикл: **дані → тренування → реєстр → сервінг →
> моніторинг → CI/CD**. Цей README наповнюється по кожній HW.

---

## HW1 — Управління даними (Data Management)

**Мета:** власна система розмітки + версіонований відтворюваний датасет.
На відміну від капстоуну (де мітки брали готовими з `zefang-liu`), тут — **реальна
ручна розмітка** і датасет під версіонуванням замість «захардкоджених» у ноутбуці даних.

**🎥 Демо (4 хв):** https://www.loom.com/share/ea492f8e34b741e08e02bb17ba28ca7b

### Стек

| Компонент | Інструмент | Доступ |
|---|---|---|
| Розмітка | **Label Studio** (docker) | http://localhost:8080 |
| Сховище (S3-сумісне) | **MinIO** (docker) | API `:9000`, консоль http://localhost:9001 (`minioadmin`/`minioadmin`) |
| Версіонування | **DVC** (remote = MinIO, bucket `phishing-dvc-storage`) | — |

### Схема розмітки (дві мітки в одній задачі)

```xml
<View>
  <Text name="email" value="$text"/>
  <Choices name="verdict" toName="email" choice="single" required="true">
    <Choice value="Safe"/>
    <Choice value="Phishing"/>
  </Choices>
  <!-- obviousness має сенс лише для фішингу; для Safe рейтинг прихований і не вимагається -->
  <View visibleWhen="choice-selected" whenTagName="verdict" whenChoiceValue="Phishing">
    <Header value="Наскільки очевидні ознаки фішингу? (1 = ознаки приховані, лист переконливо імітує легітимний; 10 = ознаки явні й однозначні)"/>
    <Rating name="obviousness" toName="email" maxRating="10" icon="star" required="true"/>
  </View>
</View>
```

- **`verdict` (Safe/Phishing)** — бінарна мітка, сумісна з наявною моделлю
  → піде у тренування / augmentation-пул (HW2).
- **`obviousness` 1–10** — людська оцінка ступеня очевидності ознак фішингу
  (1 = ознаки приховані, лист переконливо імітує легітимний; 10 = ознаки явні
  й однозначні). Ставиться **лише для листів, позначених `Phishing`** (для `Safe`
  рейтинг прихований і не вимагається — очевидність ознак фішингу для легітимного
  листа не визначена → `obviousness=None`).
  Це ground truth для тієї самої шкали, що її видає модель (каліброване `P(phish)`),
  тож слугує **калібраційно-оцінювальним сигналом** (Spearman: human vs model) у HW2
  і drift-наративом у HW4. *30–40 прикладів замало для регресійного fine-tune — тому
  1–10 це eval/калібрація, а не пряма ціль тренування.*

### Вибірка для розмітки (~35 листів)

~20 корпоративних (із `synthetic_benchmark.csv`, збалансовано по
`obvious_phish / subtle_phish / legit` — повний діапазон очевидності) +
~15 публічних (held-out із `test.parquet`, стратифіковано по мітці). Покриває
domain-gap public ↔ corporate (центральний наратив проєкту).

### Структура

```
phishing-scorer/
├── docker-compose.yml          # label-studio + minio (+ авто-створення bucket)
├── requirements.txt
├── src/
│   ├── synth.py                # генератор корпоративних листів + held-out бенчмарк (з капстоуну)
│   └── build_label_sample.py   # raw -> label_tasks.json; export -> labeled parquet
├── data/                       # DVC-tracked (не в git; див. data.dvc)
│   ├── raw/                     #   synthetic_benchmark.csv, test.parquet
│   ├── tasks/                   #   label_tasks.json (вхід у Label Studio)
│   └── labeled/                 #   labeled_v1.parquet / labeled_v2.parquet (export)
└── notebooks/
    └── phishing_scorer.ipynb   # дослідницький звіт капстоуну (F0–F10)
```

---

## Як відтворити HW1

> Команди `dvc` запускаються з **кореня репозиторію** (там лежить `.dvc/`).
> Python-середовище — `requirements.txt` (`pip install -r Course-Project/phishing-scorer/requirements.txt`).

### 1. Підняти сервіси

```bash
cd Course-Project/phishing-scorer
docker compose up -d        # label-studio :8080, minio :9000/:9001, bucket створюється автоматично
```

### 2. Згенерувати вибірку для розмітки

```bash
python src/build_label_sample.py tasks      # -> data/tasks/label_tasks.json (детерміновано, seed=13)
```

### 3. Розмітити в Label Studio (http://localhost:8080)

1. Зареєструвати локальний акаунт, створити проєкт.
2. **Settings → Labeling Interface** → вставити XML-конфіг (вище).
3. **Import** → `data/tasks/label_tasks.json`.
4. Розмітити ~35 завдань: обрати `Safe/Phishing`, для `Phishing` — `obviousness` 1–10.
5. **Export → JSON** → зберегти у `data/labeled/` (напр. `data_labled_v1.json`).

### 4. Звести export у датасет

```bash
python src/build_label_sample.py parse data/labeled/data_labled_v1.json labeled_v1.parquet
# -> data/labeled/labeled_v1.parquet  (колонки: text, verdict, obviousness, source, category, ...)
```

---

## Версіонування датасету (DVC + MinIO)

DVC ініціалізовано в корені репо; remote `minio` налаштовано на bucket
`phishing-dvc-storage`. Креди лежать у `.dvc/config.local` (gitignored), не в git.
Усі команди — з кореня репо.

```bash
# (одноразово, якщо клонуєш заново — креди remote)
dvc remote modify --local minio access_key_id minioadmin
dvc remote modify --local minio secret_access_key minioadmin

# --- версія v1 (35 розмічених: 21 phishing / 14 safe) ---
dvc add Course-Project/phishing-scorer/data
git add .dvc/config .dvcignore Course-Project/phishing-scorer
git commit -m "HW1: dataset v1 (labeled)"
git tag v1
dvc push                      # дані -> MinIO

# --- версія v2: дорозмітка ще ~10 (disjoint батч) ---
python Course-Project/phishing-scorer/src/build_label_sample.py tasks v2
#   -> data/tasks/label_tasks_v2.json (5 corporate + 5 public, не перетинаються з v1)
# Import у Label Studio -> розмітити -> Export JSON у data/labeled/data_labled_v2.json
python Course-Project/phishing-scorer/src/build_label_sample.py \
       parse data/labeled/data_labled_v2.json labeled_v2.parquet \
       --append labeled_v1.parquet        # v2 = v1 + новий батч (~45 рядків)
dvc add Course-Project/phishing-scorer/data
git add Course-Project/phishing-scorer/data.dvc
git commit -m "HW1: dataset v2 (expanded +10)"
git tag v2
dvc push

# --- відкат між версіями ---
git checkout v1 && dvc checkout     # повертає датасет v1
git checkout hw1-data-management && dvc checkout   # назад до актуального

# --- відновлення на свіжому клоні ---
git clone <repo> && cd <repo>
dvc remote modify --local minio access_key_id minioadmin
dvc remote modify --local minio secret_access_key minioadmin
dvc pull
```

## Лінія даних (data lineage)

```
raw (synthetic_benchmark.csv + test.parquet)
  └─ build_label_sample.py tasks ─► data/tasks/label_tasks.json
       └─ Label Studio (verdict + obviousness) ─► export JSON
            └─ build_label_sample.py parse ─► data/labeled/labeled_v{1,2}.parquet
                 └─ dvc add + git tag v{1,2} + dvc push ─► MinIO (версіонований датасет)
```

## Для чого ці дані далі

- **`verdict`** → тренування / augmentation-пул, continue-train (HW2).
- **`obviousness` 1–10** → калібрація моделі (Spearman vs `P(phish)`, HW2) і
  drift-моніторинг public <-> corporate (HW4).
- Той самий rendered-text контракт → сервінг `POST /score` (HW3).

---

# HW2 — Тренування моделей та трекінг експериментів

**Мета:** параметризований пайплайн тренування + трекінг (W&B) + реєстр моделей.

**🎥 Демо (2 хв):** https://www.loom.com/share/4fb9883c456d4e1fa4e0f6f844083747

> Тренувальний датасет — публічні `train/val/test.parquet` (~12k, DVC). 45 ручних
> міток із HW1 замалі для тренування — вони слугують **калібраційним eval**
> (obviousness vs модельне `P(phish)`), зшиваючи HW1 → HW2.

### Стек і запуски

| Що | Інструмент |
|---|---|
| Тренування | `src/train.py` (HF Trainer, device-agnostic: cuda → mps → cpu), params у `params.yaml` |
| Трекінг | **Weights & Biases** (публічний проєкт `phishing-scorer`) — метрики, гіперпараметри, артефакти |
| Реєстр | W&B Artifacts → Model Registry (`distilbert-base`, `distilbert-aug`) |
| GPU | важкі ран­и DistilBERT — на **Colab** (`notebooks/train_colab.ipynb`), бо локально лише MPS |

Порівнювані запуски (кожен = окремий W&B run):
- `baseline` — TF-IDF + LogReg (точка відліку, F1 ≈ 0.981);
- `distilbert --variant base` — fine-tune на публічних даних;
- `distilbert --variant aug` — continue-train на корпоративному синтетичному міксі (рецепт F9).

### Як запустити

```bash
# логін у трекер (один раз)
wandb login

# baseline + base — локально (baseline швидкий; base на MPS повільніше)
python src/train.py baseline
python src/train.py distilbert --variant base

# важкі ран­и на Colab GPU — див. notebooks/train_colab.ipynb
#   (clone гілки → wandb login → train.py base/aug; дані з HF через DATA_SOURCE=hf)

# augmented (потребує базової моделі)
python src/train.py distilbert --variant aug --base-model models/distilbert-base
```

Параметри (`params.yaml`): `model`, `max_length`, `epochs`, `lr`, `batch_size`,
`weight_decay`, рецепт `augment`, `wandb.project`. Env-оверайди: `DATA_SOURCE=hf`,
`WANDB_PROJECT`.

### Реєстр моделей

Кожен ран вантажить модель як W&B-артефакт (`distilbert-base`, `distilbert-aug`).
Залінковано в нову W&B **Registry** (тип `model`), колекції:
- `wandb-registry-model/distilbert-base` (alias `base`)
- `wandb-registry-model/distilbert-aug` (alias `aug`)

```python
# як це зроблено (новий Registry; старий model-registry мігровано)
run = wandb.init(project="phishing-scorer", job_type="registry")
art = run.use_artifact("distilbert-aug:latest")
run.link_artifact(art, target_path="wandb-registry-model/distilbert-aug", aliases=["aug"])
```

HW3 тягтиме модель із реєстру за колекцією/аліасом
(`use_artifact("wandb-registry-model/distilbert-aug:aug")`).

### Артефакти HW2

- `src/preprocess.py` — спільний `html_to_scoring_text` (контракт train/serve).
- `src/data.py` — `load_splits()` (parquet/DVC) або `rebuild()` (HF, для Colab).
- `src/train.py` — baseline + DistilBERT (base/aug) з W&B.
- `params.yaml` — гіперпараметри. Моделі — у W&B (не в git; `models/`, `out/`, `wandb/` ігноруються).

**W&B проєкт:** https://wandb.ai/denkondrat13-set-university/phishing-scorer

---

# HW3 — Інференс (FastAPI + Docker, ONNX-INT8)

Сервіс, що **тягне модель із W&B Model Registry** (а не хардкодить її в репо) і віддає
калібрований вердикт + шкалу очевидності фішингу для сирого листа. Вхід — `subject`+`html`;
сервіс сам застосовує **той самий** контракт препроцесингу `html_to_scoring_text`, що й на
тренуванні (нема train/serve skew), і температурну калібрацію.

Два бекенди під реальний Whalen-юзкейс (реактивний скоринг у редакторі лурів):
- **`/predict`** → **ONNX-INT8** (за замовч.) — швидкий шлях для per-keystroke скорингу;
- **`/explain`** → **PyTorch + Captum** (Integrated Gradients) — токенні атрибуції для
  інлайн-підсвітки; on-demand (клік «Explain»), тому латентність тут не критична, а
  PyTorch-модель вантажиться лінійно — при першому виклику.

### Стек

| Компонент | Вибір |
|---|---|
| Сервінг | FastAPI + Uvicorn у Docker (CPU) |
| Швидкий бекенд | ONNX Runtime, `wandb-registry-model/distilbert-aug-onnx:int8` (дефолт) |
| Explain / fallback | PyTorch, `wandb-registry-model/distilbert-aug:aug` |
| Контракт | сирий лист → `html_to_scoring_text` → DistilBERT → `softmax(logits/T)` |

### Ендпоінти

| Метод | Шлях | Опис |
|---|---|---|
| `POST` | `/predict` | скоринг одного листа (ONNX-INT8) |
| `POST` | `/predict/batch` | скоринг списку листів |
| `POST` | `/explain` | скоринг + токенні атрибуції (PyTorch, on-demand) |
| `GET` | `/health` | статус сервісу + бекенд |
| `GET` | `/docs` | інтерактивний Swagger UI |

Відповідь `/predict`:

```json
{ "label": "phishing", "p_phish": 0.987, "raw_p": 0.981, "obviousness_1_10": 9.9 }
```

`p_phish` — калібрована ймовірність (temperature scaling), `obviousness_1_10 = 1 + 9·p_phish`
— людиноорієнтована шкала «наскільки очевидний фішинг» (головний вихід для Whalen).
`/explain` додає `tokens: [{token, attr}]`: `+attr` тягне у бік **phishing**, `−attr` — у бік **legit**.

### 0. (одноразово) Зареєструвати ONNX-INT8 у реєстрі

Експорт тягне PyTorch-`aug` із реєстру → ONNX → INT8 → parity-чек → реєструє нову колекцію
`distilbert-aug-onnx`. Локальний Python не потрібен — запускаємо **всередині serve-образу**:

```bash
cd Course-Project/phishing-scorer
docker compose build serve
docker compose run --rm --entrypoint python serve export_onnx.py
# -> wandb-registry-model/distilbert-aug-onnx:int8
```

### Як запустити (єдиний стек HW1–HW3)

`docker-compose.yml` піднімає все паралельно без конфліктів портів:

| Сервіс | URL | ДЗ |
|---|---|---|
| `label-studio` | http://localhost:8080 | HW1 |
| `minio` console | http://localhost:9001 | HW1 |
| `serve` (Swagger `/docs`) | **http://localhost:8088** | HW3 |

```bash
cd Course-Project/phishing-scorer
docker compose up -d              # весь стек (serve тягне модель за WANDB_API_KEY із ./.env)
# або лише інференс:
docker compose up -d serve

# PyTorch-бекенд замість ONNX (fallback):  BACKEND=torch docker compose up -d serve
```

Сервіс на старті тягне ONNX-INT8 у контейнер і слухає `:8088`. PyTorch-модель для `/explain`
завантажиться при першому виклику.

### Як надіслати тестовий запит

```bash
# наочне демо для показу (що надіслали → вердикт, очевидність, час, ключові елементи)
python serve/demo.py

curl http://localhost:8088/health

# скоринг
curl -X POST http://localhost:8088/predict -H 'Content-Type: application/json' \
  -d '{"subject":"URGENT wire transfer needed now",
       "html":"<p>Process a $48,000 wire to a new vendor immediately. Keep this confidential.</p>"}'

# пояснення (топ-токени)
curl -X POST http://localhost:8088/explain -H 'Content-Type: application/json' \
  -d '{"subject":"URGENT wire transfer","html":"<p>verify your password now</p>","top_k":8}'
```

Або відкрити **http://localhost:8088/docs** (Swagger → «Try it out»). `serve/demo.py` і
`serve/test_client.py` — на stdlib, тож запускаються системним `python3` без залежностей.

### Латентність (ONNX-INT8 vs PyTorch)

Виміряно на демо-прогоні в Docker (CPU, `/predict`, 20 запитів, короткий лист):

| Бекенд | median | p90 | розмір | parity (max \|Δ p_phish\|) |
|---|---|---|---|---|
| PyTorch FP32 | 19.0 ms | 21.5 ms | 268 MB | — |
| **ONNX-INT8** (дефолт) | **13.3 ms** | 19.5 ms | **67 MB** | **0.0014** |

- ONNX-INT8: **×4 менша** модель, ~**1.4× нижча** латентність на одиночному короткому запиті
  (на батчах/throughput виграш більший); INT8 практично не змінює вихід (`max |Δ p_phish| = 0.0014`).
- `/explain` (PyTorch + IG): ~**660 ms** у теплому стані; перший виклик ~40 s (лінива підвантаження
  PyTorch-моделі з реєстру + load).
- У реальному редакторі `/predict` викликається з **дебаунсом** (~150–250 ms), не на кожен натиск,
  тож 13 ms з великим запасом покриває реактивний скоринг.

### Артефакти HW3 (`serve/`)

- `scoring.py` — спільний post-processing (препроцес-контракт → калібрація T → формат) для обох бекендів.
- `onnx_infer.py` — `OnnxScorer` (ONNX Runtime), дефолтний швидкий `/predict`.
- `infer.py` — `TorchScorer` (PyTorch), fallback `BACKEND=torch`.
- `explain.py` — `Explainer` (Captum LayerIntegratedGradients) для `/explain`.
- `export_onnx.py` — офлайн-експорт ONNX-INT8 + parity + реєстрація `distilbert-aug-onnx`.
- `download_model.py` — тягне ONNX/torch-колекції з реєстру (env-конфіг колекцій/аліасів).
- `main.py` — FastAPI (`/predict`, `/predict/batch`, `/explain`, `/health`, `/docs`).
- `preprocess.py` — копія контракту з `src/` (серверна нормалізація байт-у-байт як на тренуванні).
- `Dockerfile` / `start.sh` — CPU-образ; `start.sh` валідує `WANDB_API_KEY`.
- `sample_emails.json` — демо-приклади (2 фішинг + 2 legit).
- `demo.py` — наочне демо для відео (надіслано → вердикт/очевидність/час/ключові елементи).
- `test_client.py` — компактний клієнт (predict + explain одним прогоном).

### Нюанси

- Температуру `T=1.33` калібрували на логітах **base**-моделі (`data/raw/calibration.json`);
  для `aug` вона реюзається як апроксимація — керується env `CALIB_T`.
- ONNX-INT8 — це формат handoff у Whalen: без PyTorch на інференсі, ×4 менша модель і нижча
  латентність (виміряно вище), що робить реактивний per-keystroke скоринг дешевим. Explain (IG)
  потребує градієнтів, тому лишається на PyTorch і викликається on-demand.

---

# HW4 — Моніторинг та Observability

Поверх HW3-сервісу інференсу піднято моніторинг: FastAPI експонує метрики на `/metrics`,
**Prometheus** їх збирає, **Grafana** малює дашборд (авто-провіжн із репо). Бонусом —
**Evidently** локальний drift-звіт (data + prediction drift) без хмари/ClickHouse.

**Whalen-звʼязка:** для реактивного per-keystroke скорингу latency — це прямий SLO редактора лур,
а дрифт вхідного тексту/скорів (нові стилі лур від ред-тімерів) — сигнал на перетренування.

### Стек
- **Метрики + інструментація:** `prometheus-client` + `prometheus-fastapi-instrumentator` (у `serve/`).
- **Збір:** Prometheus (scrape `serve:8080/metrics`, 15 s).
- **Дашборди:** Grafana (datasource + dashboard як provisioning-файли в git — піднімається готовим).
- **Дрифт (бонус):** Evidently (`DataDriftPreset`) → self-contained HTML.

### Метрики

| Метрика | Тип | Що показує |
|---|---|---|
| `phishing_predictions_total{verdict,backend,endpoint}` | Counter | **передбачень/хв** (обовʼязкове), розбивка по вердикту |
| `phishing_inference_latency_seconds` | Histogram | **час обробки моделлю** (обовʼязкове): avg, p50/p95/p99 |
| `phishing_p_phish` | Histogram | live-розподіл каліброваного P(phish) — prediction-drift на око |
| `phishing_obviousness` | Histogram | розподіл шкали 1–10 (продуктова метрика лур) |
| `http_request_duration_seconds` | Histogram | HTTP RPS + latency по ендпоінтах (авто, instrumentator) |

### Дашборд Grafana

Панелі (auto-provision, `monitoring/grafana/provisioning/dashboards/phishing-scorer.json`):
predictions/min · avg inference latency · total predictions · phishing share ·
predictions/min by verdict · inference latency p50/p95/p99 · HTTP requests/min by endpoint ·
розподіл P(phish) (heatmap).

### Як запустити моніторинг

```bash
cd Course-Project/phishing-scorer
docker compose up -d                    # весь стек: serve + prometheus + grafana (+ HW1)
```

Де дивитися:

| Сервіс | URL |
|---|---|
| Grafana (дашборд «Phishing-Scorer — Monitoring (HW4)») | http://localhost:3000 (admin/admin; анонім-перегляд увімкнено) |
| Prometheus (targets/queries) | http://localhost:9090 |
| serve — метрики | http://localhost:8088/metrics |

Згенерувати навантаження для дашборда (для відео):

```bash
python serve/load_gen.py                # ~5 req/s × 120 s на :8088
RPS=10 DURATION=300 python serve/load_gen.py   # важче/довше
```

### Дрифт (бонус, Evidently)

Одноразовий job: будує reference з HW1-датасету (проганяє його через `/predict/batch`),
порівнює з живим логом передбачень (`monitoring/data/predictions.jsonl`) → HTML-звіт.

```bash
# спершу треба трохи трафіку (див. load_gen.py вище), тоді:
docker compose run --rm evidently
# -> monitoring/reports/drift_report.html   (data + prediction drift по text_len, n_links, p_phish, obviousness, verdict)
```

### Перевірено E2E (Docker, CPU)

- Prometheus target `phishing-serve` → **UP**; Grafana-дашборд провіжниться автоматично.
- Під `RPS=10`: `sum(rate(phishing_predictions_total[1m]))*60` ≈ **274 передбач./хв**,
  avg inference latency ≈ **18.6 ms**, p95 ≈ **45.5 ms**.
- Evidently-звіт згенеровано (reference 35 рядків vs current 259) — дрифт по вхідних фічах і скорах видно.

<!-- Скріншоти дашборда під навантаженням: -->
<!-- ![Grafana dashboard](docs/hw4-grafana.png) -->

### Артефакти HW4

- `serve/metrics.py` — доменні Prometheus-колектори + `record_prediction()`.
- `serve/predlog.py` — append передбачень у `predictions.jsonl` (фічі для дрифту).
- `serve/load_gen.py` — генератор навантаження для демо (stdlib-only).
- `serve/main.py` — інструментація FastAPI + `/metrics`, запис метрик/логу у `/predict[/batch]`.
- `monitoring/prometheus/prometheus.yml` — scrape-конфіг.
- `monitoring/grafana/provisioning/…` — datasource + dashboard JSON.
- `monitoring/evidently/{build_reference,drift_report}.py`, `run.sh`, `Dockerfile` — drift-job.

### Нюанси

- `monitoring/data/` і `monitoring/reports/` — рантайм-дані (gitignored, лишається `.gitkeep`).
- Grafana й Prometheus резолвлять `serve`/`prometheus` по імені в межах compose-мережі;
  порти хоста (3000/9090) підібрані без конфліктів із HW1 (8080/9000/9001) та HW3 (8088).
- `docker compose down` зупиняє **весь** стек (разом із HW1 label-studio) — для запису відео
  лишай його піднятим.

---

# HW5 — CI/CD для ML (GitHub Actions)

Один ручний запуск = повна петля **train → register → build → smoke-test → publish**.
Пайплайн лежить у корені форку: `.github/workflows/ci-cd.yml`.

**Чесний дизайн під безкоштовні раннери:** справжній fine-tune DistilBERT робиться на Colab GPU;
GitHub-раннери — CPU-only з лімітом хвилин, а дані — у локальному MinIO (DVC, недосяжний з хмари).
Тому крок тренування — **CPU smoke-train** (крихітний сабсет + 1 епоха): доводить, що train-петля
працює, і **реєструє модель у W&B**, а деплой збирає serve-образ і піднімає його на цій моделі.

**Ізоляція від проду:** CI працює у W&B-проєкті `phishing-scorer-ci` і реєструє в окрему колекцію
`wandb-registry-model/distilbert-ci`. Продова `distilbert-aug` / `distilbert-aug-onnx` (яку тягне
Whalen) **не чіпається** сміттєвими CI-вагами.

### Пайплайн (`ci-cd.yml`, тригер `workflow_dispatch`)

| Job | Кроки | Ключове |
|---|---|---|
| **train** | checkout → CPU-torch + `ci/requirements-ci-train.txt` → smoke-train | `src/train.py distilbert --variant base` з `SMOKE=1 DATA_SOURCE=hf LINK_REGISTRY=distilbert-ci` → лінк у `wandb-registry-model/distilbert-ci:latest` |
| **deploy** (`needs: train`) | login GHCR → `docker build serve` → run + `/health` + `test_client.py` → `docker push` | образ `ghcr.io/<owner>/phishing-scorer-serve:{sha,latest}`; контейнер піднято з `BACKEND=torch MODEL_COLLECTION=distilbert-ci` (свіжа CI-модель) |

Другий (опційний) workflow `.github/workflows/ci.yml` — легкий per-PR build-check
(`on: pull_request`, `paths: Course-Project/phishing-scorer/**`): просто збирає serve-образ,
щоб Dockerfile не ламався. Без секретів і деплою.

### Тригери

- **`workflow_dispatch`** (головний) — ручний запуск усього пайплайна одним кліком (зручно для демо).
  Inputs: `wandb_project` (default `phishing-scorer-ci`), `ci_collection` (default `distilbert-ci`).
- **`pull_request`** (опційний, `ci.yml`) — build-check на PR, що чіпає `phishing-scorer/**`.

### Секрети (GitHub → Settings → Secrets → Actions)

| Секрет | Навіщо |
|---|---|
| `WANDB_API_KEY` | train пушить/лінкує модель у registry; deploy пулить її в контейнер |
| `GITHUB_TOKEN` | вбудований, автоматичний — push образу в GHCR (`permissions: packages: write`) |

### Як запустити

1. Додати секрет `WANDB_API_KEY` у репо.
2. GitHub → **Actions** → **CI/CD — Phishing Scorer** → **Run workflow** (гілка `hw5-cicd`).
3. `train` (зелений) реєструє CI-модель → `deploy` (зелений) публікує образ у **Packages** (GHCR).

Локально відтворити перед пушем:

```bash
cd Course-Project/phishing-scorer
# smoke-train (≈1–2 хв на CPU) — реєструє distilbert-ci
SMOKE=1 DATA_SOURCE=hf WANDB_PROJECT=phishing-scorer-ci LINK_REGISTRY=distilbert-ci \
  PYTHONPATH=src python src/train.py distilbert --variant base
# образ + smoke-test на свіжій CI-моделі
docker build -t serve-test serve
docker run -d -p 8080:8080 -e WANDB_API_KEY -e BACKEND=torch \
  -e WANDB_PROJECT=phishing-scorer-ci -e MODEL_COLLECTION=distilbert-ci -e MODEL_ALIAS=latest \
  serve-test
curl -s localhost:8080/health                       # {"status":"ok",...}
API_URL=http://localhost:8080 python3 serve/test_client.py
```

### Артефакти HW5

- `.github/workflows/ci-cd.yml` — головний пайплайн (train + deploy).
- `.github/workflows/ci.yml` — опційний per-PR build-check.
- `ci/requirements-ci-train.txt` — slim CPU-депи для smoke-train.
- `src/train.py` — env-хуки `SMOKE` (сабсемпл + 1 епоха) та `LINK_REGISTRY` (лінк у registry);
  поза CI поведінка не змінюється.

### Нюанси

- **Deploy = deployable-артефакт** (образ у GHCR) + smoke-test, а не живий хмарний сервіс —
  свідомий вибір (без хмарного акаунта/вартості). Образ готовий до `docker run` будь-де.
- Smoke-train дає **невалідну** модель (мета — довести пайплайн); справжні ваги — з Colab GPU (HW2).
- deploy стартує з `BACKEND=torch` (тягне PyTorch-модель `distilbert-ci`), бо ONNX-експорт CI-моделі
  не робимо; прод-ONNX (`distilbert-aug-onnx:int8`) лишається каноном для реального сервінгу.
- `.env` (з `WANDB_API_KEY`) ігнорується кореневим `.gitignore` — у CI ключ береться лише з Secrets.

<!-- Відео-демо (workflow_dispatch → train+deploy зелені → GHCR-пакет): <ПОСИЛАННЯ-НА-ВІДЕО> -->
