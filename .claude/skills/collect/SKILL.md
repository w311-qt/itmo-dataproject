---
name: collect
description: Use this skill when the user asks to collect data, gather news articles, populate the dataset, run data collection, or says things like "собери данные", "запусти сбор", "нужны данные", "скачай датасет". This skill runs DataCollectionAgent to fetch from HuggingFace AG News, NewsAPI, and BBC News scraping.
allowed-tools: Bash, Read, Write
---

# DataCollectionAgent

Я соберу данные из трёх источников в единый датасет. Это займёт 1-3 минуты.

**Источники:**
- HuggingFace AG News (4 класса: World / Sports / Business / Sci/Tech)
- NewsAPI.org (если есть ключ в .env)
- BBC News scraping

**Аргумент:** `$ARGUMENTS` — желаемое число сэмплов из HF (по умолчанию 5000).

## Шаг 1 — Создать директории

```bash
mkdir -p data/raw data/labeled models reports
```

## Шаг 2 — Запустить агент

```bash
python .claude/skills/collect/scripts/agent.py --max-samples $ARGUMENTS
```

Если `$ARGUMENTS` пустой — запусти без аргумента (будет 5000 сэмплов).

## Шаг 3 — Проверить результат

```bash
python -c "
import pandas as pd
df = pd.read_csv('data/raw/dataset.csv')
print('Shape:', df.shape)
print('Sources:', df['source'].value_counts().to_dict())
print('Labels:', df['label'].value_counts().to_dict())
print('Missing:', df.isnull().sum().to_dict())
"
```

## Шаг 4 — Сообщить пользователю

Расскажи пользователю:
- Итоговый размер датасета (N строк, 4 колонки)
- Сколько статей из каждого источника
- Распределение по классам
- Есть ли проблемы (например, NewsAPI вернул 0 — значит нет ключа в .env)
- Рекомендацию: готово ли к следующему шагу `/quality`

**Ожидаемый результат:** `data/raw/dataset.csv` — ~5200 строк, 3 источника, 4 класса.
