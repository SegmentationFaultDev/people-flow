# Сторонние материалы

## YOLOX-s ONNX

Источник: [OpenCV Zoo, object_detection_yolox](https://github.com/opencv/opencv_zoo/tree/a74cdfad334b102cbd8daed769fbe1d4cb1c327a/models/object_detection_yolox).
Модель `object_detection_yolox_2022nov.onnx`, лицензия Apache 2.0.
Весов в репозитории нет; `people-flow setup` скачивает их отдельно.

SHA-256: `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063`.
Размер: 35 858 002 байта. Источник, закреплённая ревизия и проверка целостности
находятся в `src/people_flow/assets.py`.
Описание и текст лицензии доступны в исходном каталоге модели.

## Демонстрационное видео

`src/people_flow/web/demo.webm` – фрагмент 00:20–00:32 исходного ролика
[DiagonalCrosswalkYongeDundas.webm](https://commons.wikimedia.org/wiki/File:DiagonalCrosswalkYongeDundas.webm).
Автор: Raysonho. Лицензия: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
Изменения: обрезка, удаление звука, уменьшение до 960×540, 12 кадров/с, кодирование VP9.
`docs/preview.jpg` и `docs/demo.gif` получены из этого фрагмента с рамками и счётчиками приложения.

## Идея

[OpenCV People Counter – PyImageSearch](https://pyimagesearch.com/2018/08/13/opencv-people-counter/),
Adrian Rosebrock, 2018. Используется как источник идеи «детекция → трекинг → пересечение линии».
Код, фотографии и обученные веса из статьи в проект не включены.

## Библиотеки

OpenCV – Apache 2.0; NumPy и SciPy – BSD; FastAPI, Uvicorn и python-multipart – MIT.
React, React DOM и Scheduler – Meta Platforms, Inc. and affiliates, MIT.
Vite добавляет лицензии библиотек интерфейса в `assets/licenses.md` при сборке.
Каждая библиотека распространяется на условиях своей лицензии; они не заменяются лицензией кода проекта.

## Шрифт Inter

Inter – Rasmus Andersson и авторы проекта Inter, лицензия SIL Open Font License 1.1.
Источник: https://github.com/google/fonts/tree/main/ofl/inter

Файл Inter[opsz,wght].ttf включён без изменения содержимого как
`src/people_flow/web/fonts/InterVariable.ttf`. Полный текст лицензии находится
рядом в `OFL.txt`. Шрифт с кириллицей раздаётся самим приложением.

## SSDLite и данные обучения

SSDLite320 MobileNetV3 Large и исходные COCO-веса – [TorchVision](https://github.com/pytorch/vision), BSD-3-Clause; текст лицензии: https://github.com/pytorch/vision/blob/v0.25.0/LICENSE.
Дообучение использует [Penn-Fudan](https://www.cis.upenn.edu/~jshi/ped_html/), Wang et al., «Object Detection Combining Recognition and Segmentation». Датасет загружается отдельно и не включён в репозиторий.
ONNX-веса и checkpoint дообучения опубликованы отдельно в приватном релизе `pedestrian-v1`.

## YOLOX-m

Исходный код и COCO-веса – [Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Apache-2.0; [лицензия](https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/LICENSE). В проекте выполнено дообучение на Penn-Fudan; источник данных и условия использования указаны выше. Ревизия, контрольные суммы и параметры экспорта закреплены в `src/people_flow/yolox_training.py` и отчёте эксперимента.
