# Модели YOLOX-m

В приложении сравниваются исходная YOLOX-m на COCO и та же архитектура после дообучения на CrowdHuman. Исходный ONNX экспортирован из официальных COCO-весов с проверкой SHA-256; обе версии принимают одинаковый RGB-вход.

Готовые ONNX-файлы и контрольные суммы доступны в [релизе models-v1](https://github.com/SegmentationFaultDev/people-flow/releases/tag/models-v1).

## YOLOX-m

Исходный код и COCO-веса – [Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Apache-2.0; [лицензия](https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/LICENSE). В проекте выполнено дообучение на CrowdHuman; источник данных и условия использования указаны ниже. Ревизия, контрольные суммы и параметры экспорта закреплены в `src/people_flow/yolox_training.py` и отчёте эксперимента.

## CrowdHuman

YOLOX-m дополнительно обучен на [CrowdHuman](https://www.crowdhuman.org/): Shao et al., «CrowdHuman: A Benchmark for Detecting Human in a Crowd». Датасет ограничен некоммерческими исследованиями и образовательным использованием; [исходные условия загрузки](https://www.crowdhuman.org/download.html) требуют отдельного принятия. Загрузчик использует зеркало `sshao0516/CrowdHuman` с закреплённой ревизией и проверкой контрольных сумм.
Экспериментальные веса и checkpoint сохранены локально в `artifacts/crowdhuman-mps-v1` для учебного использования. Параметры, происхождение и результаты сохранены в `reports/crowdhuman/`.
