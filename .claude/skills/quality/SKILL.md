---
name: quality
description: Use this skill when the user asks to check data quality, clean the dataset, fix outliers or duplicates, run quality analysis, or says "проверь качество", "почисти данные", "найди выбросы", "дубликаты", "quality check". Runs DataQualityAgent on dataset.csv → produces dataset_clean.csv.
allowed-tools: Bash, Read, Write
---

# DataQualityAgent

Я проверю качество данных и очищу датасет. Это займёт ~30 секунд.

**Что анализирую:** пропущенные значения, дубликаты, выбросы по длине текста (IQR + z-score), дисбаланс классов.

**Аргумент:** `$ARGUMENTS` — стратегия обработки выбросов: `clip_iqr` (default) | `zscore` | `drop_iqr`

## Шаг 1 — Проверить входные данные

```bash
python -c "
import pandas as pd, sys
from pathlib import Path
if not Path('data/raw/dataset.csv').exists():
    print('ERROR: data/raw/dataset.csv not found. Run /collect first.')
    sys.exit(1)
df = pd.read_csv('data/raw/dataset.csv')
print('Input:', df.shape)
"
```

Если файл не найден — скажи пользователю запустить `/collect` сначала.

## Шаг 2 — Запустить агент

```bash
python .claude/skills/quality/scripts/agent.py --strategy $ARGUMENTS
```

Если `$ARGUMENTS` пустой — запусти без аргумента (будет clip_iqr).

## Шаг 3 — Показать результаты

```bash
python -c "
import pandas as pd
raw = pd.read_csv('data/raw/dataset.csv')
clean = pd.read_csv('data/raw/dataset_clean.csv')
print('Before:', raw.shape, '| After:', clean.shape)
print('Removed:', len(raw) - len(clean), 'rows')
print('Labels after:', clean['label'].value_counts().to_dict())
print('Missing after:', clean.isnull().sum().to_dict())
"
```

## Шаг 4 — Сообщить пользователю

Расскажи:
- Сколько строк было / стало (и сколько удалено)
- Что конкретно нашёл агент: N outliers, M дубликатов
- Таблицу сравнения до/после по ключевым метрикам
- Выбранную стратегию и **почему она лучше** для данной ML-задачи
  - `clip_iqr` — лучше всего для новостей: не теряет данные, просто обрезает длинные тексты
  - `zscore` — удаляет экстремальные выбросы, теряет больше данных
  - `drop_iqr` — самый агрессивный, может потерять много нужных примеров
- Готово ли к следующему шагу `/annotate`

**Ожидаемый результат:** `data/raw/dataset_clean.csv` — ~5160 строк, 4 класса без пропусков.
