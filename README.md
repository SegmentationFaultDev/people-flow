# Industrial Defect Inspection

Находит дефекты на изображениях изделий и показывает подозрительные области.
Сравнивает обработку изображений OpenCV с поиском аномалий по признакам ResNet18.
Для подгонки моделей нужны только изображения **без дефектов**.

[![CI](https://github.com/SegmentationFaultDev/industrial-defect-inspection/actions/workflows/ci.yml/badge.svg)](https://github.com/SegmentationFaultDev/industrial-defect-inspection/actions/workflows/ci.yml)

[Запустить демо](#запуск) · [Результаты](reports/bottle/metrics.json) · [Методика](docs/methodology.md) · [Разбор ошибок](docs/errors.md)

![Работа OpenCV-модели на реальных фотографиях MVTec AD bottle: фото, карта аномалий и разметка](docs/demo.gif)

*На иллюстрации – реальные фотографии MVTec AD bottle: норма, скол и загрязнение.
Карты получены запуском OpenCV-модели. Фото и производные иллюстрации:
MVTec Software GmbH, [CC BY-NC-SA 4.0](src/defect_inspection/web/examples/ATTRIBUTION.md).
Это выбранные примеры из опубликованного test; полная оценка приведена ниже.*

## Результат на MVTec AD

Официальный test категории **bottle**: 83 фотографии, 20 нормальных и 63 с дефектами.

| Подход | Image AUROC | Image F1 | Pixel AUROC | Задержка p95 |
| - | - | - | - | - |
| OpenCV: совмещение + шаблон | 0.9540 | 0.8596 | 0.9053 | 12.3 мс |
| ResNet18 + k-NN | **0.9984** | **0.9767** | **0.9830** | 13.9 мс |

ResNet18 обнаружил все 63 дефектных изображения, но дал **3 ложных срабатывания
на 20 нормальных**. OpenCV пропустил 14 дефектов и ошибочно отметил 2 нормальных
изображения. Высокий AUROC не означает отсутствие ошибок при выбранном пороге.

Из официальных 209 нормальных train-изображений 167 используются для подгонки,
42 – для выбора порогов, seed=42. Test не используется для настройки.
Число аномальности не является вероятностью дефекта.

Задержка измерена на CPU macOS/arm64: 20 вызовов прогрева, затем 1000 последовательных
операций на каждой модели, изображения заранее декодированы. Таймер включает
обработку и расчёт аномальности, без чтения файлов и рисования.
Все p50/p90/p95/p98/p99 и исходные времена: [latency.json](reports/bottle/latency.json),
[OpenCV CSV](reports/bottle/opencv-latency.csv), [ResNet18 CSV](reports/bottle/resnet18-knn-latency.csv).
Это локальный замер без параллельной нагрузки.

## Что реализовано

**OpenCV** совмещает изображение с эталоном через ECC, сравнивает его с медианным
шаблоном в пространстве Lab и учитывает нормальную изменчивость пикселей.
Морфология и связные компоненты выделяют подозрительные области.

**ResNet18 + k-NN** использует готовый замороженный энкодер ImageNet.
Из нормальных изображений строится банк до 2048 векторов признаков.
OpenCV вычисляет расстояния до ближайших нормальных векторов и строит карту аномалий.
Нейросеть здесь не обучается с нуля и не дообучается; подгоняются нормализация,
банк признаков и пороги.

Код проекта включает подготовку данных, разбиение без утечки, обе модели,
калибровку, независимую оценку, локализацию, CLI, FastAPI и веб-интерфейс.
Подробности: [методика и ограничения](docs/methodology.md).

## Запуск

Нужны Python 3.12, [uv](https://docs.astral.sh/uv/) и доступ к приватному репозиторию
через [GitHub CLI](https://cli.github.com/).

```bash
gh repo clone SegmentationFaultDev/industrial-defect-inspection
cd industrial-defect-inspection
uv sync --locked
gh release download v0.1.0 --pattern artifacts.tar.gz
tar -xzf artifacts.tar.gz
shasum -a 256 -c artifacts/SHA256SUMS
uv run uvicorn defect_inspection.api:app --host 127.0.0.1 --port 8000
```

Открой **http://127.0.0.1:8000**. Выбери готовый пример или загрузи PNG/JPEG.
Демо показывает решение, карту аномалий, прямоугольники и время обработки.
По умолчанию открывается реальная фотография со сколом и модель `bottle/opencv`.
Три реальные фотографии уже включены в репозиторий; скачивать весь датасет для демо
не нужно. Отдельно доступны синтетические детали. При нажатии на пример интерфейс
выбирает нужную категорию, сохраняя подход OpenCV или ResNet18. Публичного размещения демо нет.

Для OpenCV-модели скачивание дополнительных весов не требуется. При первом запуске
ResNet18 torchvision скачает официальные ImageNet-веса, около 45 МБ.
Результат сохранится в стандартном кэше PyTorch. Модели и банк признаков из release
хранятся отдельно от Git. Сырые фотографии MVTec AD в release не входят.

API-документация: **http://127.0.0.1:8000/docs**.

```bash
curl -o example.png http://127.0.0.1:8000/example/real/broken
curl -X POST http://127.0.0.1:8000/predict \
  -F file=@example.png \
  -F model=bottle/opencv
```

Ответ содержит `defective`, `score`, `threshold`, `boxes`, `latency_ms`,
`overlay` и `mask` в base64 PNG. Координаты относятся к изображению 224 × 224.
`GET /health` показывает наличие локальных моделей. Ошибки загрузки изображения,
превышение лимита и отсутствие модели возвращают явный HTTP-статус.
Ограничения загрузки: 8 МиБ, 16 мегапикселей, PNG/JPEG.

## Повторить эксперимент

Все команды выполняются из корня репозитория.

```bash
uv run python -m defect_inspection download --data data/bottle
uv run python -m defect_inspection train --data data/bottle --output artifacts/bottle
uv run python -m defect_inspection evaluate --data data/bottle --output artifacts/bottle --reports reports/bottle
uv run python -m defect_inspection benchmark --data data/bottle --output artifacts/bottle --reports reports/bottle
uv run python scripts/make_media.py
```

Загрузка использует закреплённую ревизию публичного зеркала Voxel51 и скачивает
только категорию bottle. Оценка проверяет состав test и контрольные суммы изображений
и масок. Данные и артефакты должны соответствовать одному разбиению.
Отчёты и модели в указанных каталогах при повторении обновляются.

Для быстрого эксперимента на программно созданных деталях:

```bash
uv run python -m defect_inspection synthetic
uv run python -m defect_inspection train --data data/synthetic --output artifacts/synthetic
uv run python -m defect_inspection evaluate --data data/synthetic --output artifacts/synthetic --reports reports/synthetic
uv run python scripts/make_media.py --dataset synthetic
```

Генератор требует пустой каталог назначения, чтобы случайно не смешать наборы.
Добавь `--models opencv` к команде `train`, чтобы использовать только OpenCV
и обойтись без скачивания весов нейросети.
Метрики synthetic находятся [в отдельном отчёте](reports/synthetic/metrics.json);
они не характеризуют качество на реальных изделиях.

Один файл можно проверить без веб-сервера:

```bash
uv run python -m defect_inspection predict example.png \
  --model artifacts/bottle/opencv --save prediction.png
```

## Проверки и контейнер

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
docker build -t industrial-defect-inspection .
docker run --rm -p 127.0.0.1:8000:8000 industrial-defect-inspection
```

Тесты проверяют обнаружение и локализацию нового дефекта, сохранение моделей,
работу настоящего ResNet18 без сети, отсутствие утечки между наборами,
независимость порога от test, целостность данных и HTTP-контракты.
Тест ResNet18 использует случайные веса исключительно для проверки вычислительного
пути; опубликованные метрики получены с готовыми ImageNet-весами.

GitHub Actions запускает проверки, повторяет синтетический OpenCV-эксперимент
и собирает Docker-образ. Dockerfile требует распакованные `artifacts/`.
`uv.lock` фиксирует транзитивные зависимости; в Linux устанавливается CPU PyTorch.

## Данные и лицензии

Код и собственные синтетические иллюстрации – [MIT](LICENSE).
MVTec AD – **CC BY-NC-SA 4.0**, для некоммерческого использования.
Его условия относятся отдельно к данным, выбранным реальным фотографиям демо,
производным GIF/PNG и полученным из данных артефактам.
Источники, ревизии и условия готовых весов: [THIRD_PARTY.md](THIRD_PARTY.md).
