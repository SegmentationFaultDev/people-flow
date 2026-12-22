"""Download only MVTec AD bottle from a pinned, public mirror."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil

from huggingface_hub import hf_hub_download

REPO = "Voxel51/mvtec-ad"
REVISION = "30a183a3b96e3aef953f230784b123b719b09d97"


def download_bottle(root: Path) -> None:
    metadata = hf_hub_download(
        REPO, "samples.json", repo_type="dataset", revision=REVISION, token=False
    )
    samples = json.loads(Path(metadata).read_text())["samples"]
    samples = [s for s in samples if s["category"]["label"] == "bottle"]

    def copy_sample(sample: dict) -> None:
        split, defect = sample["split"], sample["defect"]["label"]
        filename = Path(sample["filepath"]).name
        target = root / split / defect / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        source = hf_hub_download(
            REPO, sample["filepath"], repo_type="dataset", revision=REVISION, token=False
        )
        shutil.copyfile(source, target)
        if "defect_mask" in sample:
            mask = hf_hub_download(
                REPO,
                sample["defect_mask"]["mask_path"],
                repo_type="dataset",
                revision=REVISION,
                token=False,
            )
            target = root / "ground_truth" / defect / f"{Path(filename).stem}_mask.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(mask, target)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(copy_sample, samples))
    provenance = {
        "dataset": "MVTec AD",
        "category": "bottle",
        "mirror": REPO,
        "revision": REVISION,
        "license": "CC-BY-NC-SA-4.0",
        "images": len(samples),
    }
    (root / "dataset.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Downloaded {len(samples)} bottle images and their defect masks to {root}")
