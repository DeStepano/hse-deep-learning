# Данные

В архиве лежат **сырые** файлы UEA:

* `ArticularyWordRecognition_TRAIN.ts`
* `ArticularyWordRecognition_TEST.ts`

Ноутбук читает их сам (`load_ts_file`), затем делает стратифицированный
split 80/20 и **только после этого** считает статистики нормализации по train.
Это устраняет утечку validation в нормализацию.

Раньше в репозитории EdgeMTSC использовался предобработанный `.npy`, где
нормализация выполнялась до split. В этой работе он оставлен только как fallback,
если `.ts` не найдены.

Условия использования исходного датасета — см. `LICENSE.md`.

## Источник и цитирование

Данные: UEA Multivariate Time Series Classification Archive.

Bagnall, A., Dau, H. A., Lines, J., Flynn, M., Large, J., Bostrom, A.,
Southam, P., Keogh, E. (2018). *The UEA multivariate time series
classification archive, 2018*. arXiv:1811.00075.
<https://www.timeseriesclassification.com/>

Лицензия исходного корпуса — см. `LICENSE.md`; данные не перелицензируются
как CC0.
