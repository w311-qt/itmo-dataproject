---
name: annotate
description: Use this skill when the user asks to annotate data, run auto-labeling, label texts with a model, generate annotation spec, export to LabelStudio, or says "разметить данные", "авторазметка", "запусти аннотацию", "нулевой шот", "zero-shot". Uses DeBERTa zero-shot model to label news texts and flags uncertain samples for human review (HITL).
allowed-tools: Bash, Read, Write, Edit
---

# AnnotationAgent

Я авторазмечу тексты zero-shot моделью DeBERTa и сформирую очередь для ручной проверки.

⚠️ **Внимание:** Модель (~300MB) скачается при первом запуске. На 200 сэмплах занимает ~5 мин, на полном датасете ~30 мин.

**Аргумент:** `$ARGUMENTS` — число сэмплов (по умолчанию 200).

## Шаг 1 — Проверить входные данные

```bash
python -c "
from pathlib import Path, sys
if not Path('data/raw/dataset_clean.csv').exists():
    print('ERROR: dataset_clean.csv not found. Run /quality first.')
    import sys; sys.exit(1)
import pandas as pd
df = pd.read_csv('data/raw/dataset_clean.csv')
print('Input:', df.shape)
"
```

## Шаг 2 — Запустить авторазметку

```bash
python .claude/skills/annotate/scripts/agent.py --sample-size $ARGUMENTS
```

Если `$ARGUMENTS` пустой — запусти без аргумента (200 сэмплов).

## Шаг 3 — Показать результаты HITL-очереди

```bash
python -c "
import pandas as pd, json
from pathlib import Path

rq = pd.read_csv('review_queue.csv')
print('Flagged samples:', len(rq))
if len(rq) > 0:
    cols = ['label', 'predicted_label', 'confidence', 'text']
    cols = [c for c in cols if c in rq.columns]
    print(rq[cols].to_string())

tasks_path = Path('reports/labelstudio_import.json')
if tasks_path.exists():
    tasks = json.load(open(tasks_path))
    print(f'LabelStudio tasks: {len(tasks)}')
"
```

## Шаг 4 — HITL: объяснить и спросить пользователя

Выведи таблицу из `review_queue.csv`. Для каждого примера где `predicted_label != label` объясни:
- Почему модель могла ошибиться (например: граничный случай Sci/Tech vs Business)
- Какой вариант правильнее — GT label или predicted label

Затем спроси пользователя:
> "Вот примеры с низкой уверенностью модели (confidence < 0.7). Посмотри на них.
> Для каких строк нужно исправить `predicted_label`? Назови номер строки и правильный класс."

## Шаг 5 — Применить исправления пользователя

После ответа пользователя примени исправления:

```python
import pandas as pd
rq = pd.read_csv('review_queue.csv')
# Пример: rq.loc[5, 'predicted_label'] = 'Business'
# Применить все исправления от пользователя...
rq.to_csv('review_queue_corrected.csv', index=False)
print('Saved review_queue_corrected.csv')
```

## Шаг 6 — Итоговый отчёт

Сообщи пользователю:
- Agreement % и Cohen's kappa
- Сколько примеров flagged (% от выборки)
- Топ-3 ошибки модели с объяснением (например: Sci/Tech vs Business — частая путаница)
- Что такое `annotation_spec.md` и зачем он нужен
- Как загрузить `labelstudio_import.json` в LabelStudio
- Готово ли к следующему шагу `/al`

**Ожидаемые файлы:**
- `reports/annotation_spec.md` — спецификация разметки
- `reports/labelstudio_import.json` — задачи для LabelStudio
- `review_queue.csv` — примеры для ручной проверки
- `review_queue_corrected.csv` — после HITL-правки
