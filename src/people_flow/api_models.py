"""Public response schemas for video analysis."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .geometry import MAX_VERTICES


class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CrossingEvent(ResponseModel):
    frame: int = Field(ge=0, description="Номер кадра события, начиная с нуля.")
    time_seconds: float = Field(ge=0, description="Время события от начала видео, секунды.")
    track_id: int = Field(
        ge=1, description="ID трека в текущем анализе, не идентификатор человека."
    )


class AreaEvent(CrossingEvent):
    direction: Literal["enter", "exit"] = Field(description="Вход в область или выход из неё.")


class LineEvent(CrossingEvent):
    direction: Literal["up", "down"] = Field(
        description="Пересечение линии снизу вверх или сверху вниз."
    )


class AreaCounts(ResponseModel):
    entered: int = Field(ge=0, description="Число подтверждённых входов в область.")
    exited: int = Field(ge=0, description="Число подтверждённых выходов из области.")


class LineCounts(ResponseModel):
    up: int = Field(ge=0, description="Число пересечений линии снизу вверх.")
    down: int = Field(ge=0, description="Число пересечений линии сверху вниз.")


class Occupancy(ResponseModel):
    current: int = Field(
        ge=0, description="Наблюдаемые подтверждённые треки внутри области в последнем кадре."
    )
    maximum: int = Field(
        ge=0, description="Максимальное наблюдаемое число треков внутри области за фрагмент."
    )


class Percentiles(ResponseModel):
    p50: float = Field(ge=0, description="p50 времени обработки кадра после прогрева, мс.")
    p90: float = Field(ge=0, description="p90 времени обработки кадра после прогрева, мс.")
    p95: float = Field(ge=0, description="p95 времени обработки кадра после прогрева, мс.")
    p98: float = Field(ge=0, description="p98 времени обработки кадра после прогрева, мс.")
    p99: float = Field(ge=0, description="p99 времени обработки кадра после прогрева, мс.")


class NoPercentiles(ResponseModel):
    pass


class Latency(ResponseModel):
    percentiles_ms: Percentiles | NoPercentiles = Field(
        description="Перцентили отдельных кадров после прогрева. Пустой объект, если таких кадров нет."
    )
    warmup_frames: int = Field(
        ge=0, description="Число кадров прогрева, исключённых из перцентилей."
    )
    observations: int = Field(ge=0, description="Число отдельных измерений после прогрева.")
    method: str = Field(description="Метод расчёта перцентилей.")
    scope: str = Field(description="Границы измеряемой операции.")
    tail_limit: bool = Field(
        description="Числа наблюдений недостаточно для надёжной оценки хвостовых перцентилей."
    )


class ResultFiles(ResponseModel):
    annotated_video: str = Field(
        alias="annotated.webm", description="Относительная ссылка на видео с разметкой."
    )
    report: str = Field(
        alias="report.json", description="Относительная ссылка на полный отчёт JSON."
    )
    events: str = Field(
        alias="events.csv", description="Относительная ссылка на события пересечения границы в CSV."
    )
    latency: str = Field(
        alias="latency.csv",
        description="Относительная ссылка на время обработки каждого кадра в CSV.",
    )


class AnalysisResult(ResponseModel):
    detector: str = Field(description="Название использованного детектора.")
    frames_processed: int = Field(ge=1, description="Число обработанных кадров.")
    source_fps: float = Field(gt=0, description="Исходная частота кадров видео, кадров/с.")
    duration_seconds: float = Field(
        gt=0, description="Длительность обработанного фрагмента, секунды."
    )
    width: int = Field(ge=2, description="Ширина обработанного видео, пиксели.")
    height: int = Field(ge=2, description="Высота обработанного видео, пиксели.")
    dead_band: float = Field(
        ge=0,
        description="Отступ в каждую сторону от границы: доля высоты для линии и меньшей стороны для области.",
    )
    anchor: Literal["bounding_box_bottom_center"] = Field(
        description="Точка проверки положения человека – нижний центр его рамки."
    )
    confirmed_track_ids: int = Field(
        ge=0, description="Число подтверждённых ID треков за анализ, не число уникальных людей."
    )
    truncated: bool = Field(
        description="Обработка остановлена по лимиту кадров, в видео остались кадры."
    )
    processing_seconds: float = Field(ge=0, description="Время обработки фрагмента, секунды.")
    processing_fps: float = Field(ge=0, description="Скорость обработки, кадров/с.")
    latency: Latency = Field(description="Измерения времени обработки кадров.")
    result_id: str = Field(description="Идентификатор результата для скачивания файлов.")
    files: ResultFiles = Field(description="Ссылки на файлы результата на этом сервере.")


Coordinate = Annotated[float, Field(ge=0, le=1)]


class AreaAnalysisResponse(AnalysisResult):
    mode: Literal["area"] = Field(description="Подсчёт в многоугольной области.")
    region: list[tuple[Coordinate, Coordinate]] = Field(
        min_length=3,
        max_length=MAX_VERTICES,
        description="Вершины области: пары x, y от 0 до 1, отсчитываемые от левого верхнего угла кадра.",
        json_schema_extra={"example": [[0.15, 0.35], [0.85, 0.35], [0.85, 0.9], [0.15, 0.9]]},
    )
    line_y: None = Field(description="В режиме области линия не используется.")
    counts: AreaCounts = Field(description="Подтверждённые входы и выходы.")
    events: list[AreaEvent] = Field(
        description="События входа и выхода в порядке обработки кадров."
    )
    occupancy: Occupancy = Field(description="Наблюдаемое число треков внутри области.")


class LineAnalysisResponse(AnalysisResult):
    mode: Literal["line"] = Field(description="Подсчёт пересечений горизонтальной линии.")
    region: None = Field(description="В режиме линии область не используется.")
    line_y: float = Field(
        gt=0, lt=1, description="Положение линии как доля высоты кадра от верхнего края."
    )
    counts: LineCounts = Field(description="Подтверждённые пересечения линии в двух направлениях.")
    events: list[LineEvent] = Field(
        description="События пересечения линии в порядке обработки кадров."
    )


AnalysisResponse = Annotated[
    AreaAnalysisResponse | LineAnalysisResponse,
    Field(discriminator="mode"),
]
