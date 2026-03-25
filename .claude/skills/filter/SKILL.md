---
name: filter
description: Use this skill when the user wants to filter news by category, collect only specific topics, or select certain classes from the dataset. Triggers on phrases like "только спорт", "хочу только бизнес новости", "filter by category", "collect only tech news", "мне нужны только World и Sports", "отфильтруй датасет", "собери только технологии", "выбери категории". Supports both filtering an existing dataset and fresh collection for specific categories.
allowed-tools: Bash, Read, Write
---

# FilterAgent — выбор категорий

Я помогу тебе собрать или отфильтровать новости по нужным категориям.

**Доступные категории:** `World` | `Sports` | `Business` | `Sci/Tech`

**Режимы:**
- `filter` — отфильтровать из уже собранного датасета (быстро, ~1 сек)
- `collect` — собрать свежие данные только по нужным категориям (~2-3 мин)

---

## Шаг 1 — Уточнить у пользователя (если категории не указаны в $ARGUMENTS)

Если `$ARGUMENTS` пустой или неясный — спроси:

> "Какие категории новостей тебе нужны?
>
> Доступные: **World** (международные), **Sports** (спорт), **Business** (экономика), **Sci/Tech** (технологии/наука)
>
> Пример: 'только Sports и Business' или 'всё кроме World'"

Жди ответа и разбери категории.

---

## Шаг 2 — Определить режим

Разбери `$ARGUMENTS`:
- Ищи названия категорий (case-insensitive): World, Sports, Business, Sci/Tech, tech, спорт, бизнес и т.д.
- Если есть слово `collect` или `fresh` — используй режим `collect`
- Иначе — режим `filter` (из существующего датасета)

---

## Шаг 3 — Запустить агент

**Режим filter** (из существующего датасета):
```bash
python .claude/skills/filter/scripts/agent.py --mode filter --categories "CATEGORIES_HERE"
```

**Режим collect** (свежие данные):
```bash
python .claude/skills/filter/scripts/agent.py --mode collect --categories "CATEGORIES_HERE" --max-per-class 1000
```

Замени `CATEGORIES_HERE` на категории через запятую, например `Sports,Business`.

---

## Шаг 4 — Проверить результат

```bash
python -c "
import pandas as pd
from pathlib import Path
out = Path('data/raw/dataset_filtered.csv')
if out.exists():
    df = pd.read_csv(out)
    print('Shape:', df.shape)
    print('Labels:', df['label'].value_counts().to_dict())
    print('Sources:', df['source'].value_counts().to_dict())
    print('Sample texts:')
    for _, row in df.groupby('label').first().iterrows():
        print(f'  [{row.name}] {str(row[\"text\"])[:80]}...')
"
```

---

## Шаг 5 — Сообщить пользователю

Расскажи:
- Сколько записей получилось по каждой категории
- Из каких источников данные
- Примеры заголовков из каждой выбранной категории (1-2 штуки)
- **Следующий шаг:** предложи варианты:
  - "Хочешь очистить этот датасет? → `/quality`"
  - "Хочешь разметить точнее? → `/annotate`"
  - "Хочешь запустить полный пайплайн на этих данных? → `/pipeline fast`"

**Результат:** `data/raw/dataset_filtered.csv` — отфильтрованный датасет.

---

## Примеры использования

| Что сказал пользователь | Что делаю |
|------------------------|-----------|
| "хочу только спорт" | filter, categories=Sports |
| "собери tech и business новости" | filter, categories=Sci/Tech,Business |
| "мне нужны свежие политические новости" | collect, categories=World |
| "всё кроме спорта" | filter, categories=World,Business,Sci/Tech |
| "только два класса: World и Sci/Tech" | filter, categories=World,Sci/Tech |
