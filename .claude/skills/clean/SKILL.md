---
name: clean
description: Use this skill when the user wants to reset the project, delete collected data, start fresh, clean up files, remove old datasets, or says "очисти данные", "сбрось всё", "начни заново", "clean data", "reset", "удали датасет", "хочу начать с чистого листа", "удали старые данные". Selectively removes data/raw, data/labeled, models, reports, or review files.
allowed-tools: Bash, Read, Write
---

# CleanAgent — сброс данных

Я удалю указанные файлы и папки, чтобы можно было начать заново.

**Уровни чистки:**
- `all` — удалить всё (data/, models/, reports/, очереди)
- `data` — только данные (data/raw/, data/labeled/) ← **по умолчанию**
- `models` — только модели (models/)
- `reports` — только отчёты и графики (reports/)
- `processed` — только обработанные данные (dataset_clean.csv, dataset_filtered.csv, dataset_final.csv)
- `queue` — только очереди ревью (review_queue*.csv)

## Шаг 1 — Уточнить что удалять

Разбери `$ARGUMENTS`:
- Если пусто или `data` → удалить data/raw/ и data/labeled/
- Если `all` → удалить всё
- Если другой уровень → удалить только соответствующее

Если неясно — спроси пользователя:
> "Что именно удалить?
> - `data` — только собранные данные (можно перезапустить /collect)
> - `all` — полный сброс (данные + модели + отчёты)
> - `processed` — только обработанные файлы (dataset_clean.csv и т.д.), сырые данные оставить
> - `queue` — только очереди ревью"

## Шаг 2 — Показать что будет удалено

```bash
python -c "
from pathlib import Path
import os

targets = {
    'data/raw/dataset.csv': Path('data/raw/dataset.csv'),
    'data/raw/dataset_clean.csv': Path('data/raw/dataset_clean.csv'),
    'data/raw/dataset_filtered.csv': Path('data/raw/dataset_filtered.csv'),
    'data/labeled/': Path('data/labeled'),
    'models/': Path('models'),
    'reports/': Path('reports'),
    'review_queue.csv': Path('review_queue.csv'),
    'review_queue_corrected.csv': Path('review_queue_corrected.csv'),
}

print('Текущее состояние:')
for name, p in targets.items():
    if p.is_dir():
        files = list(p.rglob('*'))
        size = sum(f.stat().st_size for f in files if f.is_file())
        print(f'  {name} — {len(files)} файлов, {size//1024} KB')
    elif p.exists():
        size = p.stat().st_size
        print(f'  {name} — {size//1024} KB')
    else:
        print(f'  {name} — не существует')
"
```

## Шаг 3 — Запросить подтверждение

Выведи список что будет удалено и спроси:
> "Удалить эти файлы? (да / нет)"

Жди ответа. Если пользователь не подтвердил — отмени операцию.

## Шаг 4 — Выполнить очистку

В зависимости от уровня выполни нужные команды:

**Уровень `data`:**
```bash
python -c "
import shutil, os
from pathlib import Path

removed = []
for p in ['data/raw/dataset.csv', 'data/raw/dataset_clean.csv',
          'data/raw/dataset_filtered.csv', 'data/labeled']:
    path = Path(p)
    if path.is_dir():
        shutil.rmtree(path)
        Path(p).mkdir(parents=True, exist_ok=True)
        removed.append(p + ' (очищена)')
    elif path.exists():
        path.unlink()
        removed.append(p)

for r in removed:
    print('Удалено:', r)
print('Готово. Можно запускать /collect заново.')
"
```

**Уровень `processed`:**
```bash
python -c "
from pathlib import Path
removed = []
for p in ['data/raw/dataset_clean.csv', 'data/raw/dataset_filtered.csv',
          'data/labeled/dataset_final.csv']:
    path = Path(p)
    if path.exists():
        path.unlink()
        removed.append(p)
print('Удалено:', removed)
print('Сырые данные (dataset.csv) сохранены.')
"
```

**Уровень `all`:**
```bash
python -c "
import shutil
from pathlib import Path

removed = []
dirs = ['data/raw', 'data/labeled', 'models', 'reports']
files = ['review_queue.csv', 'review_queue_corrected.csv']

for d in dirs:
    p = Path(d)
    if p.exists():
        shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)
        removed.append(d + '/ (очищена)')

for f in files:
    p = Path(f)
    if p.exists():
        p.unlink()
        removed.append(f)

for r in removed:
    print('Удалено:', r)
print('Полный сброс выполнен. Запускай /collect чтобы начать заново.')
"
```

**Уровень `models`:**
```bash
python -c "
import shutil
from pathlib import Path
p = Path('models')
if p.exists():
    shutil.rmtree(p)
    p.mkdir()
    print('models/ очищена')
else:
    print('models/ уже пустая')
"
```

**Уровень `reports`:**
```bash
python -c "
import shutil
from pathlib import Path
p = Path('reports')
if p.exists():
    shutil.rmtree(p)
    p.mkdir()
    print('reports/ очищена')
else:
    print('reports/ уже пустая')
"
```

**Уровень `queue`:**
```bash
python -c "
from pathlib import Path
for f in ['review_queue.csv', 'review_queue_corrected.csv']:
    p = Path(f)
    if p.exists():
        p.unlink()
        print('Удалено:', f)
"
```

## Шаг 5 — Итог

Сообщи пользователю:
- Что именно было удалено
- Какой следующий шаг: "Теперь запусти `/collect` чтобы собрать свежие данные"
- Если были удалены только processed файлы: "Сырые данные сохранены, можно сразу запустить `/quality`"
