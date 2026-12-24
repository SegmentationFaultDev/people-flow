# People Flow

Подсчёт людей в многоугольной области видео: детекция, трекинг, занятость, входы и выходы.

![Пример детекции и подсчёта](docs/demo.gif)

## Реализация

- Два варианта YOLOX-m в ONNX: исходная модель и дообученная на датасете CrowdHuman.
- Редактор многоугольной области, включая вогнутую: рисование, перетаскивание и удаление вершин.
- Входы, выходы, текущая и максимальная наблюдаемая занятость области.
- CLI, FastAPI и браузерный интерфейс на React + TypeScript.
- Ограничения размера загрузки, числа кадров и параллельных обработок; Docker и CI.

YOLOX-m дообучена целиком на CrowdHuman. Для этого проекта я реализовал обработку видео,
трекинг, правила подсчёта, отчёты.

## Запуск

Python 3.12, [uv](https://docs.astral.sh/uv/) и Node.js 24 LTS.

```bash
cd frontend
npm ci
npm run build
cd ..
uv sync --locked
uv run people-flow setup --detector yolox
uv run people-flow setup --detector yolox-crowdhuman
uv run uvicorn people_flow.api:app --host 127.0.0.1 --port 8000
```

Открыть `/video-analysis`, выбрать свой видеофайл, выделить область и запустить анализ.
Кнопка «Нарисовать» начинает новый контур. Отметьте вершины на видео и нажмите «Готово».
Вершины можно перетаскивать или перемещать стрелками; Delete удаляет вершину.
`models/yolox-crowdhuman.onnx` содержит проверенные веса модели CrowdHuman.
В веб-интерфейсе по умолчанию выбрана «YOLOX-m».

```bash
uv run people-flow analyze src/people_flow/web/demo.webm --detector yolox-crowdhuman --region docs/region.json --output outputs/demo
```

Пример области в `docs/region.json` содержит массив нормированных координат:
`[[0.15,0.35],[0.85,0.35],[0.85,0.9],[0.15,0.9]]`.

Результаты: `annotated.webm`, `report.json`, `events.csv`, `latency.csv`. Путь к весам можно задать через `--weights`; для сервера – `PEOPLE_FLOW_CROWDHUMAN_MODEL` или `PEOPLE_FLOW_MODEL` в зависимости от детектора.

## Разработка интерфейса

React-компоненты параметров, видео, редактора области и результатов. Геометрия и запросы к API вынесены в отдельные TypeScript-модули.

Для разработки запусти FastAPI, затем в другом терминале:

```bash
cd frontend
npm ci
npm run dev
```

Vite выводит адрес сервера; открой путь `/video-analysis/`.
Сборка находится в `src/people_flow/web/app`.

## Docker

```bash
uv run people-flow setup --detector yolox
uv run people-flow setup --detector yolox-crowdhuman
docker build -t people-flow .
docker run --rm -p 127.0.0.1:8000:8000 -v "$(pwd)/models:/app/models:ro" people-flow
```

Веса скачиваются из [релиза models-v1](https://github.com/SegmentationFaultDev/people-flow/releases/tag/models-v1) в `models/` с проверкой SHA-256. В Git и Docker-образ они не включены; для контейнера каталог подключается командой выше.

API хранит последние восемь завершённых результатов
во временной папке контейнера. Для сохранения между запусками задай `PEOPLE_FLOW_RESULTS_DIR`
и подключи каталог как volume.

## API

```bash
curl -F file=@video.mp4 -F detector=yolox-crowdhuman -F 'region=[[0.15,0.35],[0.85,0.35],[0.85,0.9],[0.15,0.9]]' -F confidence=0.35 \
  -F max_frames=900 http://127.0.0.1:8000/video-analysis/analyze
```

`POST /video-analysis/analyze` возвращает счётчики `entered`/`exited`, `occupancy.current` и `occupancy.maximum`, события и ссылки на файлы.
`GET /video-analysis/health` проверяет доступность сервиса и наличие файла весов.
Описание запросов – `/video-analysis/docs`.

## Результат

Вход – подтверждённый переход трека снаружи внутрь области, выход – обратно.
Первое появление уже внутри входом не считается. «Люди в области» показывает
видимые подтверждённые треки в последнем кадре обработанного фрагмента.
Максимум за фрагмент находится в JSON. Исчезновение трека не считается выходом,
поэтому счётчики не гарантируют баланс присутствующих.
`confirmed_track_ids` – число треков, а не уникальных людей.

Обработка ограничена 128 МиБ на файл, 16 Мп на входной кадр,
3600 кадрами и двумя одновременными задачами на процесс. При достижении лимита кадров
возвращается `truncated=true`.

## Проверки

```bash
cd frontend
npm run format:check
npm test
npm run build
cd ..
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

Vitest и React Testing Library проверяют редактирование области, загрузку видео,
запрос анализа, отображение результатов и обработку ошибок.
Python-тесты проверяют геометрию области, входы и выходы, дрожание у границ, пропуски детекций, смену порядка людей,
реальные видеофайлы и API.
Методика измерения и ограничения – [docs/methodology.md](docs/methodology.md).

## Дообучение детектора

Дообучение на CrowdHuman – [блокнот](notebooks/YOLOX_m_CrowdHuman.ipynb). Команда ниже экспортирует исходную модель.

```bash
uv run --extra training --extra yolox python -m people_flow.yolox_training --source data/YOLOX --checkpoint data/yolox_m.pth --output artifacts/crowdhuman-mps-v1/baseline.onnx
```

Команды `people-flow setup --detector yolox` и `people-flow setup --detector yolox-crowdhuman` скачивают готовые ONNX-веса из Releases; существующий корректный файл используется повторно. Готовые веса должны быть подготовлены до запуска сервера; во время анализа ничего не скачивается.
