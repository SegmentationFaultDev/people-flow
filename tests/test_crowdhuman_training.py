import cv2
import numpy as np
import pytest


def training_module():
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from people_flow import crowdhuman_training

    return crowdhuman_training


def test_objectness_ignores_only_negative_anchors_and_keeps_classification():
    module = training_module()
    torch = module.torch
    criterion = module.IgnoreObjectness(torch.nn.BCEWithLogitsLoss(reduction="none"))
    criterion.excluded = torch.tensor([[True], [True], [False]])
    logits = torch.zeros(3, 1, requires_grad=True)
    loss = criterion(logits, torch.tensor([[0.0], [1.0], [0.0]]))
    loss.sum().backward()
    assert logits.grad[0] == 0
    assert logits.grad[1] < 0 and logits.grad[2] > 0
    assert criterion(torch.zeros(3, 80), torch.zeros(3, 80)).count_nonzero() == 240


def test_anchor_mask_geometry_and_empty_ignored_regions():
    module = training_module()
    torch = module.torch
    centers = module.anchor_centers(torch.device("cpu"))
    assert centers.shape == (8400, 2)
    mask = module.ignored_anchor_mask([torch.tensor([[0, 0, 8, 8]]), torch.empty(0, 4)], centers)
    assert mask.shape == (16800, 1)
    assert mask[0] and mask[1:6400].sum() == 0
    assert mask[8400:].sum() == 0


def test_collation_keeps_more_than_fifty_people_and_does_not_invent_targets():
    module = training_module()
    torch = module.torch
    image = torch.zeros(3, 2, 2)
    labels = torch.ones(120, 5)
    _, targets, _ = module.collate_images(
        [(image, labels, torch.empty(0, 4)), (image, torch.empty(0, 5), torch.empty(0, 4))]
    )
    assert targets.shape == (2, 120, 5)
    assert torch.equal(targets[0], labels)
    assert targets[1].count_nonzero() == 0


def test_training_geometry_matches_rgb_runtime_and_ignored_boxes(tmp_path):
    module = training_module()
    from people_flow.crowdhuman import CrowdSample

    image = tmp_path / "image.png"
    cv2.imwrite(str(image), np.full((20, 40, 3), (10, 20, 30), dtype=np.uint8))
    sample = CrowdSample(
        "person",
        image,
        np.array([[5, 2, 15, 18]], dtype=np.float32),
        np.array([[20, 1, 30, 5]], dtype=np.float32),
    )
    tensor, labels, ignored = module.CrowdImages([sample], augment=False)[0]
    assert tensor[:, 100, 100].tolist() == [30, 20, 10]
    np.testing.assert_array_equal(labels[0].numpy(), [0, 160, 160, 160, 256])
    np.testing.assert_array_equal(ignored.numpy(), [[320, 16, 480, 80]])
