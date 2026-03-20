# Data Science Pipeline: News Topic Classification

End-to-end ML pipeline for classifying news articles into 4 categories:
**World**, **Sports**, **Business**, **Sci/Tech**.

Pipeline: `DataCollectionAgent → DataQualityAgent → AnnotationAgent → ActiveLearningAgent → Training`

---

## 1. Описание задачи и датасета

**Задача**: multiclass text classification — автоматическое определение тематики новостного текста.

**Модальность**: текст (заголовки и описания новостей).

**Классы** (4):
- **World** — международные новости, геополитика, дипломатия
- **Sports** — спортивные события, результаты, трансферы
- **Business** — экономика, рынки, финансы, компании
- **Sci/Tech** — наука, технологии, гаджеты, исследования

**Источники данных**:
| Источник | Тип | Объём |
|----------|-----|-------|
| AG News (HuggingFace) | Open dataset | ~5000 samples |
| NewsAPI | REST API | до 400 samples |
| BBC News | Web scraping | ~80 samples |

**Схема данных**:
| Column | Type | Description |
|--------|------|-------------|
| `text` | str | Текст новости |
| `label` | str | Тематическая категория |
| `source` | str | Источник (hf:ag_news / api:newsapi / scrape:bbc) |
| `collected_at` | str | ISO timestamp сбора |

---

## 2. Что делал каждый агент

### DataCollectionAgent (Задание 1)
- Загрузил AG News из HuggingFace (5000 сэмплов, стратифицированная выборка)
- Скрейпил BBC News (секции world, sport, business, technology) через BeautifulSoup
- Поддержка NewsAPI для актуальных новостей (требует API-ключ)
- Объединение в единую схему с дедупликацией

### DataQualityAgent (Задание 2)
- Обнаружил 218 outliers по длине текста (IQR-метод), 0 пропусков, 0 дубликатов
- Применил 2 стратегии: IQR clipping (clip_iqr) и z-score filtering
- **Выбрана стратегия IQR**: сохраняет больше данных, обрезая длинные тексты вместо удаления
- Итог: 5023 samples после чистки (-60 выбросов)

### AnnotationAgent (Задание 3)
- Zero-shot classification (`deberta-v3-base-zeroshot-v2.0`) для авторазметки
- Cohen's kappa = 0.83, agreement = 87% с ground truth
- Сгенерирована спецификация разметки (annotation_spec.md)
- Экспорт в формат LabelStudio (JSON)
- HITL: флаг сэмплов с confidence < 0.7

### ActiveLearningAgent (Задание 4)
- LogReg + TF-IDF, стратегии: entropy, margin, random
- Цикл: N=50 → 10 итераций по 20 → N=250
- Entropy sampling экономит ~13% сэмплов vs random при одинаковом качестве
- Learning curves визуализированы

---

## 3. Human-in-the-Loop

**Точка HITL**: после авторазметки (Step 3.5 в пайплайне).

Процесс:
1. AnnotationAgent авторазмечает данные zero-shot классификатором
2. Сэмплы с confidence < 0.7 попадают в `review_queue.csv`
3. Человек открывает CSV, проверяет `predicted_label`, исправляет ошибки
4. Сохраняет как `review_queue_corrected.csv`
5. При повторном запуске пайплайн подхватывает исправления

На 500 samples: ~35 flagged (~7%), из них типичные ошибки — путаница Business/Sci/Tech
для новостей о tech-компаниях.

---

## 4. Метрики качества

| Этап | Метрика | Значение |
|------|---------|----------|
| Collection | Samples collected | 5083 |
| Quality | Samples after cleaning | 5023 |
| Quality | Outliers removed/clipped | 218 (60 dropped, 158 clipped) |
| Annotation | Cohen's kappa | 0.83 |
| Annotation | Agreement | 87% |
| Annotation | Mean confidence | 0.94 |
| AL | Entropy savings vs random | ~13% |
| **Final Model** | **Accuracy** | **0.855** |
| **Final Model** | **F1 (macro)** | **0.853** |

---

## 5. Ретроспектива

**Что сработало**:
- AG News как основной источник — чистый, сбалансированный, хорошо изученный датасет
- Zero-shot classification показал 87% agreement без fine-tuning
- Pipeline as code — воспроизводимость одной командой
- IQR clipping — прагматичный подход к outliers для текстовых данных

**Что можно улучшить**:
- BBC scraping даёт мало данных из-за динамической структуры сайта; RSS feeds были бы стабильнее
- Active Learning на малых выборках (50-150) нестабилен для TF-IDF + LogReg; transformer-based модель показала бы больший выигрыш
- Zero-shot inference медленный (~10 сек/batch); можно ускорить через ONNX или distillation

**Что бы сделал иначе**:
- Использовал бы DistilBERT вместо LogReg для финальной модели (+5-10% accuracy)
- Добавил бы Streamlit-дашборд для HITL вместо CSV-файлов
- Использовал бы margin sampling вместо entropy — он стабильнее на малых выборках

---

## Project Structure

```
agents/
    data_collection_agent.py    # Task 1: data collection
    data_quality_agent.py       # Task 2: data quality
    annotation_agent.py         # Task 3: annotation
    al_agent.py                 # Task 4: active learning
config.yaml                    # Source configuration
run_pipeline.py                # Full pipeline (one command)
notebooks/
    eda.ipynb                   # EDA (Task 1)
    data_quality.ipynb          # Quality analysis (Task 2)
    annotation.ipynb            # Annotation analysis (Task 3)
    al_experiment.ipynb         # AL experiments (Task 4)
data/
    raw/                        # Raw & cleaned data
    labeled/                    # Final labeled dataset
models/                         # Trained models (.joblib)
reports/                        # Quality, annotation, AL reports + plots
review_queue.csv               # HITL review queue
requirements.txt
```

## Quick Start

```bash
# 1. Clone & setup
git clone <repo-url>
cd itmo-ds
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Set NewsAPI key
set NEWSAPI_KEY=your_key      # Windows
# export NEWSAPI_KEY=your_key # Linux/Mac

# 4. Run full pipeline (with annotation — slow, ~30min)
python run_pipeline.py

# 4b. Run pipeline without zero-shot (fast, uses ground truth labels)
python run_pipeline.py --skip-annotation

# 5. Run individual agents
python -m agents.data_collection_agent
python -m agents.data_quality_agent
python -m agents.annotation_agent
python -m agents.al_agent

# 6. Run notebooks
jupyter notebook notebooks/
```

## Agents API

```python
# DataCollectionAgent
from agents.data_collection_agent import DataCollectionAgent
agent = DataCollectionAgent(config='config.yaml')
df = agent.run()  # → pd.DataFrame [text, label, source, collected_at]

# DataQualityAgent
from agents.data_quality_agent import DataQualityAgent
agent = DataQualityAgent()
report = agent.detect_issues(df)
df_clean = agent.fix(df, strategy={'missing': 'drop', 'duplicates': 'drop', 'outliers': 'clip_iqr'})
comparison = agent.compare(df, df_clean)

# AnnotationAgent
from agents.annotation_agent import AnnotationAgent
agent = AnnotationAgent(modality='text')
df_labeled = agent.auto_label(df)
spec = agent.generate_spec(df, task='topic_classification')
metrics = agent.check_quality(df_labeled)
agent.export_to_labelstudio(df_labeled)

# ActiveLearningAgent
from agents.al_agent import ActiveLearningAgent
agent = ActiveLearningAgent(model='logreg')
history = agent.run_cycle(labeled_df, pool_df, strategy='entropy', n_iterations=5, batch_size=20)
agent.report([history])
```
