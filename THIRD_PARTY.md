# Данные, модели и материалы

Наши исходники – [MIT](LICENSE). Эта лицензия не заменяет условия данных и моделей.

- **MVTec AD**: Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger,
  *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*,
  CVPR 2019. [Официальная страница](https://www.mvtec.com/research-teaching/datasets/mvtec-ad),
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
  В Git включены три выбранные тестовые фотографии и две маски для локального
  демо, с исходными контрольными суммами и атрибуцией в
  [web/examples](src/defect_inspection/web/examples/ATTRIBUTION.md).
  Они и производные `docs/demo.gif` / `docs/preview.png` – CC BY-NC-SA 4.0.
  Полный датасет и исходные фотографии в release не входят.
  Банк признаков и шаблон, полученные из MVTec AD, предназначены для некоммерческого
  учебного использования с соблюдением исходных условий, отдельно от MIT-кода.
- **Зеркало**: [Voxel51/mvtec-ad](https://huggingface.co/datasets/Voxel51/mvtec-ad),
  ревизия `30a183a3b96e3aef953f230784b123b719b09d97`.
  В `fiftyone.yml` зеркала указана другая лицензия; используем условия
  оригинального MVTec AD, подтверждённые также карточкой зеркала.
- **ResNet18**: готовые ImageNet-1K веса
  [torchvision ResNet18 IMAGENET1K_V1](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
  Веса загружаются torchvision с официального сервера PyTorch и не перераспространяются
  в release. Код torchvision – BSD-3-Clause; условия исходных данных ImageNet
  следует учитывать отдельно.
- Синтетические изображения и маски созданы нашим генератором; к ним применяется MIT.
  Они не являются фотографиями MVTec AD. Основной GIF теперь использует реальные
  фотографии и лицензируется отдельно, как указано выше.
- Идея визуального контроля аномалий: [OpenCV.org, Top Computer Vision Projects](https://opencv.org/blog/top-computer-vision-projects/).
  Реализация проекта написана отдельно; код из учебных руководств не копировался.
