# News Topic Classification

Проект по курсу Data Science в ИТМО. Пайплайн для классификации новостей на 4 темы: **World**, **Sports**, **Business**, **Sci/Tech**.

Данные собираются из трёх источников, чистятся, размечаются zero-shot моделью с ручной проверкой, затем отбираются через active learning и идут на обучение финальной модели.

---

## Что здесь реализовано

Четыре агента, каждый отвечает за свой этап:

**DataCollectionAgent** — собирает новости из AG News (HuggingFace), NewsAPI и BBC. Все источники приводятся к единой схеме: `text`, `label`, `source`, `collected_at`. Итог — около 5200 строк с дедупликацией.

**DataQualityAgent** — ищет пропуски, дубликаты и выбросы по длине текста. Поддерживает две стратегии чистки на выбор: `clip_iqr` (обрезает слишком длинные тексты) и `zscore` (удаляет экстремальные выбросы). В нашем случае clip_iqr лучше — теряем меньше данных. После чистки остаётся ~5000 строк.

**AnnotationAgent** — авторазметка через zero-shot классификатор (`deberta-v3-base-zeroshot-v2.0`). Agreement с GT-метками 87%, kappa 0.83. Примеры с confidence < 0.7 идут в `review_queue.csv` на ручную проверку. Есть экспорт в формат LabelStudio.

**ActiveLearningAgent** — сравнивает три стратегии отбора данных для разметки: entropy, margin, random. Старт с 50 примеров, 5 итераций по 20. Entropy экономит ~13% разметки по сравнению с random при том же качестве.

Финальная модель — TF-IDF + Logistic Regression. Accuracy 0.855, F1 macro 0.853.

---

## Human-in-the-Loop

После авторазметки агент флагает неуверенные предсказания в `review_queue.csv`. Там видно `label` (правильный ответ из AG News), `predicted_label` (что сказала модель) и `confidence`. Самые частые ошибки — путаница Business/Sci/Tech на новостях про tech-компании (типа "Apple reports record revenue").

Человек просматривает, исправляет нужные строки, сохраняет как `review_queue_corrected.csv` — и дальше эти правки идут в датасет.

---

## Метрики

| Этап             | Результат                           |
|------------------|-------------------------------------|
| Сбор             | 5083 примера, 3 источника           |
| Чистка           | 5021 после clip_iqr (-62 outliers)  |
| Авторазметка     | kappa 0.83, agreement 87%           |
| Active Learning  | entropy экономит ~13% vs random     |
| Финальная модель | accuracy 0.855, F1 0.853            |

---

## Структура проекта

```
.claude/skills/          — агенты как Claude Code скиллы
    collect/             — сбор данных
    quality/             — чистка
    filter/              — фильтрация по категориям
    annotate/            — авторазметка + HITL
    al/                  — active learning
    pipeline/            — мастер-пайплайн
    clean/               — сброс данных

data/raw/                — сырые и очищенные данные
data/labeled/            — финальный датасет
models/                  — обученная модель (.joblib)
reports/                 — графики и отчёты
notebooks/               — EDA и эксперименты
review_queue.csv         — очередь ручной проверки
requirements.txt
```

---
