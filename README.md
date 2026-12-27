# arrhythmia
## ЛР6 — FastAPI-сервис

Установить зависимости ЛР6: `pip install -r requirements-lab6.txt`.

Запуск основного API: `python -m services.run_api` (порт 8000).

Запуск отдельного мониторинга: `python -m services.run_monitor` (порт 8001).

Контрактные и нагрузочные проверки: `python -m pytest -q tests/test_lab6_service.py`.

Отчёт и артефакты ЛР6 находятся в `reports/LAB6/`.

## ЛР7 — параллельный инференс и дрейф

Установить зависимости: `pip install -r requirements_lab7.txt`.

Запуск эксперимента и формирование артефактов: `python scripts/run_lab7.py`.

Пакетный инференс: `POST /predict/batch` с JSON `{"items": [{"features": [279 чисел]}, ...]}`.

Тесты ЛР7: `python -m pytest -q tests/test_lab7_service.py`.
Отчёт и результаты находятся в `reports/LAB7/`.
