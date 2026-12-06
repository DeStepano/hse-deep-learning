# Сдача ДЗ1 EdgeMTSC

## Что опубликовать

Локальная ветка `main` содержит финальную версию. Публичный GitHub
`DeStepano/hse-deep-learning` нужно обновить:

```bash
git push origin main --tags
```

После push проверьте, что HEAD на GitHub совпадает с локальным (`git log -1`) и
что видны коммиты `35e0715` (audit fixes) и последующие. Если GitHub показывает
старый `a28d3db`, push не выполнен.

## Основные коммиты

| Коммит | Что содержит |
|---|---|
| `dd97d34` | experiment code: raw `.ts`, split-before-normalization, symmetric SyntheticCorr, checkpoint-SRP |
| `7327662` | финальные CPU-результаты, README, executed report |
| `35e0715` | audit fixes: CI-CNN/multiscale wording, Path/loss/SRP/time, Kaggle metadata |
| `d02038d` | executed report: fit time, no empty std column |

`results/MANIFEST.json` фиксирует `experiment_code_commit=dd97d34`,
`results_commit=7327662`, `submission_commit=35e0715`, seed 42 и SHA256
checkpoint'ов.

## Kaggle

* Основной публичный прогон: <https://www.kaggle.com/code/lisalizka/hw1-edge-mtsc-final-cpu>
* Smoke: <https://www.kaggle.com/code/lisalizka/hw1-edge-mtsc-final-smoke>
* Metadata: `kaggle/final_cpu/`, `kaggle/final_smoke/`; старые metadata удалены,
  `kaggle/runner` и `kaggle/model_smoke` помечены как исторические.

Проверьте обе ссылки в приватном окне без входа в Kaggle. Если ссылка не
открывается, сделайте соответствующее ядро публичным в Kaggle UI. Dataset
`lisalizka/hw1-edgemtsc-data` может оставаться приватным: сырые `.ts` лежат в
`data/` и репозиторий самодостаточен для проверки.

## Отчёт

* `report.ipynb` — исполненный отчёт (outputs сохранены).
* `README.md` — тот же отчёт в markdown.
* `results/conclusion.md` — выводы.
* `results/checkpoints/` и `results/srp_checks.csv` — доказательство SRP.
