"""OpenCV template baseline and a frozen ImageNet feature nearest-neighbour model."""

from pathlib import Path
import json

import cv2
import numpy as np

from .data import IMAGE_SIZE, read_image, resize


def image_score(heatmap: np.ndarray) -> float:
    return float(np.quantile(heatmap, 0.995))


class TemplateModel:
    name = "opencv"

    def align(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        image = resize(image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        reference = cv2.cvtColor(self.reference, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cv2.findTransformECC(
                reference,
                gray,
                warp,
                cv2.MOTION_EUCLIDEAN,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4),
                None,
                5,
            )
        except cv2.error:
            return image, None
        aligned = cv2.warpAffine(
            image,
            warp,
            (IMAGE_SIZE, IMAGE_SIZE),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return aligned, warp

    def fit(self, paths: list[Path], seed: int = 42) -> None:
        self.reference = resize(read_image(paths[0]))
        labs = np.stack(
            [
                cv2.cvtColor(self.align(read_image(p))[0], cv2.COLOR_BGR2LAB).astype(np.float32)
                for p in paths
            ]
        )
        self.template = np.median(labs, axis=0)
        self.scale = np.maximum(np.median(np.abs(labs - self.template), axis=0) * 1.4826, 8)

    def predict(self, image: np.ndarray) -> np.ndarray:
        aligned, warp = self.align(image)
        lab = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
        residual = np.mean(np.abs(lab - self.template) / self.scale, axis=2)
        heatmap = cv2.GaussianBlur(residual, (5, 5), 0)
        # Return scores in the original resized image coordinates, including when ECC succeeds.
        if warp is None:
            return heatmap
        return cv2.warpAffine(
            heatmap,
            warp,
            (IMAGE_SIZE, IMAGE_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    def save(self, folder: Path) -> None:
        np.savez_compressed(
            folder / "model.npz", reference=self.reference, template=self.template, scale=self.scale
        )

    def load(self, folder: Path) -> None:
        with np.load(folder / "model.npz", allow_pickle=False) as data:
            self.reference = data["reference"]
            self.template = data["template"]
            self.scale = data["scale"]


class FeatureModel:
    name = "resnet18-knn"

    def __init__(self) -> None:
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        torch.set_num_threads(2)
        self.torch = torch
        network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
        for parameter in network.parameters():
            parameter.requires_grad_(False)
        self.network = network

    def features(self, image: np.ndarray) -> np.ndarray:
        torch = self.torch
        rgb = cv2.cvtColor(resize(image), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        rgb = (rgb - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        x = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0)
        net = self.network
        with torch.inference_mode():
            x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
            level1 = net.layer1(x)
            level2 = net.layer2(level1)
            levels = [
                torch.nn.functional.adaptive_avg_pool2d(f, (14, 14)) for f in (level1, level2)
            ]
            features = torch.cat(levels, dim=1)[0].permute(1, 2, 0).numpy()
        return features.reshape(-1, 192).copy()

    def fit(self, paths: list[Path], seed: int = 42) -> None:
        patches = np.concatenate([self.features(read_image(p)) for p in paths])
        self.mean = patches.mean(axis=0)
        self.scale = np.maximum(patches.std(axis=0), 0.1)
        rng = np.random.default_rng(seed)
        selection = rng.choice(len(patches), min(2048, len(patches)), replace=False)
        self.bank = ((patches[selection] - self.mean) / self.scale).astype(np.float32)

    def predict(self, image: np.ndarray) -> np.ndarray:
        patches = ((self.features(image) - self.mean) / self.scale).astype(np.float32)
        distances, _ = cv2.batchDistance(patches, self.bank, cv2.CV_32F, normType=cv2.NORM_L2, K=1)
        heatmap = cv2.resize(distances.reshape(14, 14), (IMAGE_SIZE, IMAGE_SIZE))
        return cv2.GaussianBlur(heatmap, (15, 15), 2)

    def save(self, folder: Path) -> None:
        np.savez_compressed(folder / "model.npz", mean=self.mean, scale=self.scale, bank=self.bank)

    def load(self, folder: Path) -> None:
        with np.load(folder / "model.npz", allow_pickle=False) as data:
            self.mean = data["mean"]
            self.scale = data["scale"]
            self.bank = data["bank"]


def create_model(name: str) -> TemplateModel | FeatureModel:
    if name == "opencv":
        return TemplateModel()
    if name == "resnet18-knn":
        return FeatureModel()
    raise ValueError(f"Unknown model: {name}")


def load_model(folder: Path) -> tuple[TemplateModel | FeatureModel, dict]:
    metadata = json.loads((folder / "metadata.json").read_text())
    model = create_model(metadata["model"])
    model.load(folder)
    return model, metadata
