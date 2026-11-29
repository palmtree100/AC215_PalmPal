"""Unit tests for the building blocks of train.py (each function on its own)."""
import random
from types import SimpleNamespace

import numpy as np
import pytest
import timm
import torch
import torch.nn as nn
from PIL import Image

import train


# --- model names -----------------------------------------------------------

@pytest.mark.parametrize("friendly, timm_name", sorted(train.TIMM_NAMES.items()))
def test_friendly_model_names_map_to_real_timm_models(friendly, timm_name):
    assert timm.is_model(timm_name), f"{friendly} -> {timm_name} is not a timm model"


# --- seeding / device ------------------------------------------------------

def test_seed_everything_makes_random_draws_repeatable():
    def draws():
        return random.random(), float(np.random.rand()), float(torch.rand(1))
    train.seed_everything(123)
    first = draws()
    train.seed_everything(123)
    assert draws() == first


@pytest.mark.parametrize("mps, cuda, expected", [
    (True, False, "mps"),     # Apple-Silicon GPU
    (False, True, "cuda"),    # NVIDIA GPU (Vertex AI)
    (True, True, "mps"),      # train.py prefers MPS when both exist
    (False, False, "cpu"),
])
def test_pick_device(monkeypatch, mps, cuda, expected):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    assert train.pick_device().type == expected


# --- subsample_indices -----------------------------------------------------

FAKE_DS = SimpleNamespace(targets=[0] * 5 + [1] * 3 + [2] * 8)   # class sizes 5, 3, 8


@pytest.mark.parametrize("samples_per_class, expected_sizes", [
    (0, [5, 3, 8]),       # 0 = keep everything
    (2, [2, 2, 2]),
    (4, [4, 3, 4]),       # a class smaller than the cap keeps all its images
    (100, [5, 3, 8]),
])
def test_subsample_indices_caps_each_class(samples_per_class, expected_sizes):
    keep = train.subsample_indices(FAKE_DS, samples_per_class, seed=42)

    sizes = [sum(1 for i in keep if FAKE_DS.targets[i] == c) for c in range(3)]
    assert sizes == expected_sizes
    assert len(keep) == len(set(keep))


def test_subsample_indices_is_seeded():
    a = train.subsample_indices(FAKE_DS, 2, seed=1)
    assert train.subsample_indices(FAKE_DS, 2, seed=1) == a
    assert any(train.subsample_indices(FAKE_DS, 2, seed=s) != a for s in range(2, 10))


# --- build_transforms ------------------------------------------------------

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


@pytest.mark.parametrize("input_size", [32, 64, 224])
def test_transforms_output_the_model_input_size(input_size):
    train_tf, eval_tf = train.build_transforms(input_size, MEAN, STD)
    img = Image.new("RGB", (300, 200), (255, 255, 255))

    assert tuple(eval_tf(img).shape) == (3, input_size, input_size)
    assert tuple(train_tf(img).shape) == (3, input_size, input_size)


def test_eval_transform_normalizes_with_given_mean_std():
    _, eval_tf = train.build_transforms(8, MEAN, STD)
    pixel = eval_tf(Image.new("RGB", (8, 8), (255, 255, 255)))[:, 0, 0]   # white pixel
    torch.testing.assert_close(pixel, torch.tensor([(1 - m) / s for m, s in zip(MEAN, STD)]))


def test_make_loader_subset_and_batch_size(tiny_config, tiny_dataset):
    _, eval_tf = train.build_transforms(32, MEAN, STD)
    loader = train.make_loader(tiny_dataset / "train", eval_tf, shuffle=False, indices=[0, 1, 2])

    images, labels = next(iter(loader))
    assert len(loader.dataset) == 3
    assert tuple(images.shape) == (3, 3, 32, 32)


# --- set_trainability / freeze_norm_eval -----------------------------------

def trainable_leaves(model):
    head = set(model.get_classifier().modules())
    return [m for m in model.modules()
            if not list(m.children()) and m not in head
            and any(p.requires_grad for p in m.parameters(recurse=False))]


@pytest.mark.parametrize("unfreeze_n", [0, 1, 4, 10_000])
def test_set_trainability_unfreezes_top_n_non_norm_layers(unfreeze_n):
    model = timm.create_model("test_efficientnet", pretrained=False, num_classes=3)
    all_backbone = [m for m in model.modules()
                    if not list(m.children()) and list(m.parameters(recurse=False))
                    and m not in set(model.get_classifier().modules())
                    and not isinstance(m, train.NORM_TYPES)]

    train.set_trainability(model, unfreeze_n)

    assert all(p.requires_grad for p in model.get_classifier().parameters())   # head always trains
    unfrozen = trainable_leaves(model)
    assert len(unfrozen) == min(unfreeze_n, len(all_backbone))
    assert not any(isinstance(m, train.NORM_TYPES) for m in unfrozen)           # norm layers stay frozen
    if unfrozen:                                                                # ...and they are the TOP layers
        assert unfrozen == all_backbone[len(all_backbone) - len(unfrozen):]


def test_freeze_norm_eval_only_switches_frozen_norm_layers():
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.BatchNorm2d(4))
    model[1].weight.requires_grad = False
    model[1].bias.requires_grad = False
    model.train()

    train.freeze_norm_eval(model)

    assert model[1].training is False      # frozen BN: running stats no longer updated
    assert model[2].training is True       # trainable BN keeps training


# --- run_epoch -------------------------------------------------------------

class FixedLogits(nn.Module):
    """Returns preset logits regardless of the input (has one parameter so it can be trained)."""

    def __init__(self, logits):
        super().__init__()
        self.logits = torch.tensor(logits, dtype=torch.float32)
        self.bias = nn.Parameter(torch.zeros(self.logits.shape[1]))

    def forward(self, x):
        return self.logits + self.bias


# 6 classes, 3 images. Image 0: right at top-1. Image 1: right only within top-5. Image 2: wrong.
LOGITS = [[9, 1, 2, 3, 4, 5],
          [9, 8, 7, 6, 5, 4],
          [1, 2, 3, 4, 5, 9]]


@pytest.mark.parametrize("labels, top1, top5", [
    ([0, 0, 5], 1.0, 1.0),
    ([0, 4, 0], 1 / 3, 2 / 3),
    ([1, 5, 1], 0.0, 1 / 3),      # only image 2's label (class 1) is in its top-5
])
def test_run_epoch_eval_metrics(labels, top1, top5):
    loader = [(torch.zeros(3, 1), torch.tensor(labels))]

    out = train.run_epoch(FixedLogits(LOGITS), loader, nn.CrossEntropyLoss(), torch.device("cpu"))

    assert out["top1"] == pytest.approx(top1)
    assert out["top5"] == pytest.approx(top5)
    assert list(out["y_true"]) == labels
    assert out["loss"] > 0


def test_run_epoch_training_updates_weights_and_restores_grad_mode():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(12, 3))
    before = model[1].weight.detach().clone()
    loader = [(torch.randn(4, 3, 2, 2), torch.tensor([0, 1, 2, 0]))]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

    train.run_epoch(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"), optimizer)

    assert not torch.equal(model[1].weight, before)
    assert torch.is_grad_enabled()


def test_run_epoch_with_empty_loader_returns_zeros():
    out = train.run_epoch(FixedLogits(LOGITS), [], nn.CrossEntropyLoss(), torch.device("cpu"))
    assert (out["top1"], out["top5"], out["loss"]) == (0, 0, 0.0)


# --- macro_f1 --------------------------------------------------------------

@pytest.mark.parametrize("y_true, y_pred, expected", [
    ([0, 1, 2], [0, 1, 2], 1.0),          # perfect
    ([0, 1, 2], [1, 2, 0], 0.0),          # all wrong
    ([0, 0, 1, 1], [0, 0, 1, 0], 0.7333),  # class 0: F1 0.8, class 1: F1 0.667 -> mean 0.733
])
def test_macro_f1(y_true, y_pred, expected):
    assert train.macro_f1(y_true, y_pred) == pytest.approx(expected, abs=1e-4)


def test_macro_f1_without_sklearn_returns_none(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_sklearn(name, *args, **kwargs):
        if name.startswith("sklearn"):
            raise ImportError
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sklearn)
    assert train.macro_f1([0], [0]) is None
