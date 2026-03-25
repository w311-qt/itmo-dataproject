---
name: al
description: Use this skill when the user asks to run active learning, compare sampling strategies, plot learning curves, calculate label savings, or says "активное обучение", "запусти AL", "entropy vs random", "кривые обучения", "сравни стратегии". Runs ActiveLearningAgent comparing entropy, margin, and random strategies on LogReg + TF-IDF.
allowed-tools: Bash, Read, Write
---

# ActiveLearningAgent (Track A)

Я запущу эксперимент активного обучения и сравню стратегии отбора данных.

**Стратегии:** `entropy` (макс. энтропия), `margin` (мин. отступ), `random` (базовый уровень)
**Цикл:** старт с N=50 → 5 итераций по 20 примеров → финал N=150

**Аргументы:** `$ARGUMENTS` — стратегия (`entropy`/`margin`/`random`/`all`, default: `all`) + опционально число итераций.

## Шаг 1 — Проверить входные данные

```bash
python -c "
from pathlib import Path
import sys
if not Path('data/raw/dataset_clean.csv').exists():
    print('ERROR: dataset_clean.csv not found. Run /quality first.')
    sys.exit(1)
import pandas as pd
df = pd.read_csv('data/raw/dataset_clean.csv')
print('Input:', df.shape)
"
```

## Шаг 2 — Запустить AL-эксперимент

Разбери `$ARGUMENTS`:
- Если первое слово — стратегия (`entropy`/`margin`/`random`/`all`) → передай как `--strategy`
- Если есть число → передай как `--n-iterations`
- Если пусто → запусти `all` стратегии

```bash
python .claude/skills/al/scripts/agent.py --strategy $ARGUMENTS
```

Если `$ARGUMENTS` пустой — запусти без аргументов (все стратегии, 5 итераций).

## Шаг 3 — Показать результаты

```bash
python -c "
from pathlib import Path
import pandas as pd

if Path('reports/al_report.md').exists():
    print(open('reports/al_report.md').read())

print('learning_curve.png:', Path('reports/learning_curve.png').exists())
print('dataset_final.csv:', Path('data/labeled/dataset_final.csv').exists())
"
```

## Шаг 4 — Сообщить пользователю

Выведи таблицу результатов:
```
| Стратегия | Финальный Accuracy | Финальный F1 |
|-----------|-------------------|--------------|
| entropy   | X.XXX             | X.XXX        |
| margin    | X.XXX             | X.XXX        |
| random    | X.XXX             | X.XXX        |
```

Объясни результаты:
- **Какая стратегия лучшая** и почему
- **Сколько примеров сэкономлено** при entropy/margin vs random при том же качестве
- **Почему entropy может быть нестабильным** на малых выборках (мало классов → низкая энтропия у уверенной модели)
- **Рекомендация:** какую стратегию использовать в финальном пайплайне
- Укажи на `reports/learning_curve.png`
- Готово ли к финальному шагу — обучению модели `/pipeline`

**Ожидаемые файлы:**
- `reports/learning_curve.png` — кривые обучения
- `reports/al_report.md` — таблица результатов
- `data/labeled/dataset_final.csv` — финальный датасет
