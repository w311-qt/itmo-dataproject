---
name: pipeline
description: Use this skill when the user asks to run the full pipeline, run all agents end-to-end, or says "запусти пайплайн", "full pipeline", "запусти всё", "полный пайплайн", "from step N". Orchestrates all 4 agents in sequence (collect, quality, annotate with HITL, active learning, final model training).
allowed-tools: Bash, Read, Write, Edit
---

# Master Pipeline

Я запущу полный пайплайн поэтапно с human-in-the-loop точкой проверки.

**Режимы:**
- `full` — все шаги включая zero-shot annotation (~45 мин)
- `fast` — annotation пропускается, используются GT-метки (~3 мин) ← **по умолчанию**
- `from:N` — начать с шага N (например `from:3` пропустит сбор и чистку)

Разбери `$ARGUMENTS`. Если пусто — используй режим `fast`.

---

## Шаг 1 — Сбор данных

> Вызови скилл `/collect` (используй Skill tool с `skill: "collect"`).

После выполнения проверь что `data/raw/dataset.csv` существует и непустой.

---

## Шаг 2 — Качество данных

> Вызови скилл `/quality` (используй Skill tool с `skill: "quality"`).

После выполнения проверь что `data/raw/dataset_clean.csv` существует.

---

## Шаг 3 — Авторазметка

**Если режим `full`:**
> Вызови скилл `/annotate` (используй Skill tool с `skill: "annotate"` и аргументом `200`).

**Если режим `fast`:**
Сообщи пользователю: "Режим fast — annotation пропускается, используются GT-метки из AG News (confidence=1.0)."

Затем выполни:
```bash
python -c "
import pandas as pd, json
from pathlib import Path
from datetime import datetime, timezone

df = pd.read_csv('data/raw/dataset_clean.csv')
df['predicted_label'] = df['label']
df['confidence'] = 1.0
df['auto_labeled_at'] = datetime.now(timezone.utc).isoformat()

Path('data/labeled').mkdir(exist_ok=True)
df.to_csv('data/labeled/dataset_final.csv', index=False)
print('Fast mode: saved', len(df), 'rows to data/labeled/dataset_final.csv')
"
```

И перейди к шагу 4 напрямую.

---

## Шаг 3.5 — Human-in-the-Loop ✋ (только в режиме `full`)

После `/annotate` выполни:
```bash
python -c "
import pandas as pd
from pathlib import Path

rq_path = 'review_queue.csv'
if Path(rq_path).exists():
    rq = pd.read_csv(rq_path)
    print('Flagged samples:', len(rq))
    if len(rq) > 0:
        cols = ['label', 'predicted_label', 'confidence', 'text']
        cols = [c for c in cols if c in rq.columns]
        print(rq[cols].sort_values('confidence').to_string())
else:
    print('No review_queue.csv found')
"
```

Выведи пользователю таблицу. Для каждого примера где `predicted_label != label` объясни почему модель ошиблась.

Спроси:
> "Это твоя HITL-точка. Проверь примеры выше. Для каких строк нужно исправить `predicted_label`? Назови номер строки и правильный класс (или напиши 'всё ок')."

Жди ответа. Примени исправления:
```python
import pandas as pd
rq = pd.read_csv('review_queue.csv')
# применить исправления от пользователя
# например: rq.loc[3, 'predicted_label'] = 'Business'
rq.to_csv('review_queue_corrected.csv', index=False)
print('Saved review_queue_corrected.csv')
```

---

## Шаг 4 — Active Learning

> Вызови скилл `/al` (используй Skill tool с `skill: "al"`).

---

## Шаг 5 — Обучение финальной модели

```bash
python -c "
import pandas as pd, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from pathlib import Path

df_path = 'data/labeled/dataset_final.csv'
df = pd.read_csv(df_path)
print('Training on', len(df), 'samples')

X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)
vec = TfidfVectorizer(max_features=15000, stop_words='english')
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(vec.fit_transform(X_train), y_train)

y_pred = model.predict(vec.transform(X_test))
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='macro')
print('Accuracy:', round(acc, 4))
print('F1 macro:', round(f1, 4))
print(classification_report(y_test, y_pred))

Path('models').mkdir(exist_ok=True)
joblib.dump({'model': model, 'vectorizer': vec}, 'models/topic_classifier.joblib')
print('Model saved: models/topic_classifier.joblib')
"
```

---

## Шаг 6 — Финальная проверка модели

```bash
python -c "
import joblib
m = joblib.load('models/topic_classifier.joblib')
model, vec = m['model'], m['vectorizer']
tests = [
    'Apple unveils new M4 MacBook Pro with AI features',
    'Manchester United wins Champions League final',
    'Federal Reserve raises interest rates amid inflation',
    'UN Security Council meets over Gaza humanitarian crisis',
]
preds = model.predict(vec.transform(tests))
probs = model.predict_proba(vec.transform(tests)).max(axis=1)
print('SANITY CHECK:')
for t, p, c in zip(tests, preds, probs):
    print(f'  [{p}] ({c:.2f}) {t}')
"
```

---

## Итоговый отчёт

После завершения всех шагов сообщи пользователю развёрнутый отчёт:

```
PIPELINE COMPLETE!

Данные:
  data/raw/dataset.csv            — сырые данные (3 источника)
  data/raw/dataset_clean.csv      — после чистки
  data/labeled/dataset_final.csv  — финальный датасет

Артефакты:
  models/topic_classifier.joblib  — обученная модель (TF-IDF + LogReg)
  reports/learning_curve.png      — AL кривые
  reports/annotation_spec.md      — спецификация разметки
  review_queue.csv                — HITL очередь (N примеров проверено)

Метрики:
  Accuracy: X.XXX
  F1 macro: X.XXX
```

Также добавь раздел **Ретроспектива**: что сработало хорошо, что можно улучшить (например: увеличить sample_size в annotate, попробовать другую модель для AL, добавить больше источников данных).
