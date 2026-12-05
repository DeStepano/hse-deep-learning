# Данные

Ноутбук ожидает файл `ArticularyWordRecognition.npy` в `/kaggle/input`
(на Kaggle он приложен как приватный dataset `lisalizka/hw1-edgemtsc-data`).

Файл — это предобработанный `ArticularyWordRecognition` из репозитория EdgeMTSC:
`All_train_data` (275, 9, 144), `All_train_label` (275,), `test_data` (300, 9, 144),
`test_label` (300,). Он создаётся загрузчиком EdgeMTSC из `.ts`-файлов:

```python
from dataloaders import ucr_uea_multivariate_npy_loader
ucr_uea_multivariate_npy_loader("ArticularyWordRecognition", valid_ratio=0.0)
```

Сырые данные в репозиторий не коммитятся (6 МБ); они лежат в
`EdgeMTSC-master/data/ArticularyWordRecognition/` и на Kaggle.

Синтетические корпуса (`Synthetic`, `SyntheticCorr`) генерируются в ноутбуке
функциями `make_synthetic_corpus` и `make_correlation_corpus`.
