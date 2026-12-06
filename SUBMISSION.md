# Сдача ДЗ1 EdgeMTSC

## Публикация

Публичный GitHub на момент повторного аудита: `f8cb619`. После текущих
исправлений локальный HEAD содержит дополнительные коммиты (`76fc405` и далее).
Обновите публичную ветку:

```bash
git push origin main --tags
```

Тег `submission` указывает на финальный локальный HEAD. После push проверьте,
что GitHub показывает этот тег/HEAD, а не `f8cb619`.

## Версии

| Роль | Commit |
|---|---|
| код эксперимента, породивший метрики | `dd97d34` |
| результаты, CSV, checkpoint, отчёт | `7327662` |
| audit fixes (формулировки, loss/time/SRP, metadata) | `35e0715` |
| latest source/docs | `76fc405` / `submission` |

`results/MANIFEST.json` хранит `experiment_code_commit`, `results_commit`,
`submission_commit` и `latest_submission_commit`. SHA256 ноутбука в манифесте
относится к исторической версии `dd97d34`, которая реально породила метрики;
текущий ноутбук отличается только последующими исправлениями текста/кода.

## Kaggle

Проверка без авторизации (HTTP):

| Ресурс | Статус |
|---|---|
| `hw1-edge-mtsc-final-cpu` | 200, публичный |
| `hw1-edge-mtsc-final-smoke` | 200, публичный |
| `hw1-edgemtsc-data` | 404 без авторизации (приватный/недоступен) |

Основной публичный прогон: <https://www.kaggle.com/code/lisalizka/hw1-edge-mtsc-final-cpu>.
Smoke: <https://www.kaggle.com/code/lisalizka/hw1-edge-mtsc-final-smoke>.

Dataset может оставаться приватным: сырые `.ts` лежат в `data/`, а `hw1_edge_mtsc.ipynb`
читает их локально. Для повторного запуска kernel с приватным dataset нужен доступ
к dataset; локальная/репозиторная воспроизводимость от него не зависит.

## CI-CNN-wide

В архивном прогоне `CI-CNN-wide` использовал `lr=1e-3` без отдельного pilot,
поэтому его accuracy 0.45 — вспомогательная диагностика и **не решающий контроль
capacity**. В `src/experiment_run.py` добавлен pilot-подбор LR по validation
SyntheticCorr; для обновления числа нужен новый Kaggle-прогон диагностики.

## Артефакты

* `report.ipynb` — исполненный отчёт с outputs.
* `README.md` и `results/conclusion.md` — выводы.
* `results/checkpoints/`, `results/srp_checks.csv`, `results/MANIFEST.json`.
* ZIP для сдачи: `/Users/stepandemanov/Desktop/DL/ДЗ1/hw1_edge_mtsc_submission.zip`
  (собирается из текущего HEAD, не из старого `321810e`).
