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
