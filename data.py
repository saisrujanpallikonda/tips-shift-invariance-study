"""
Dataset loading.

Following the paper ("No models were trained on shifted images"), training uses
NO random-crop / translation augmentation. Only an optional horizontal flip
(a flip is not a shift) - disable it with --no_hflip for the strictest setting.
"""
import os

import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

DATASET_INFO = {
    "cifar10": dict(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010),
                    size=32, num_classes=10, num_down=3),
    "cifar100": dict(mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761),
                     size=32, num_classes=100, num_down=3),
    "tiny-imagenet": dict(mean=IMAGENET_MEAN, std=IMAGENET_STD, size=64, num_classes=200, num_down=5),
    "flowers102": dict(mean=IMAGENET_MEAN, std=IMAGENET_STD, size=64, num_classes=102, num_down=5),
}


def build_transform(name: str, train: bool, hflip: bool = True):
    info = DATASET_INFO[name]
    t = []
    if name == "flowers102":
        t += [transforms.Resize(info["size"]), transforms.CenterCrop(info["size"])]
    if train and hflip:
        t.append(transforms.RandomHorizontalFlip())
    t += [transforms.ToTensor(), transforms.Normalize(info["mean"], info["std"])]
    return transforms.Compose(t)


def _tiny_class_names(root, wnids):
    words = {}
    path = os.path.join(root, "words.txt")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                k, v = line.rstrip("\n").split("\t", 1)
                words[k] = v.split(",")[0]
    return [words.get(w, w) for w in wnids]


def get_dataset(name: str, data_dir: str, train: bool, hflip: bool = True):
    """Returns (dataset, class_names)."""
    tf = build_transform(name, train, hflip)
    if name == "cifar10":
        ds = datasets.CIFAR10(data_dir, train=train, download=True, transform=tf)
        return ds, list(ds.classes)
    if name == "cifar100":
        ds = datasets.CIFAR100(data_dir, train=train, download=True, transform=tf)
        return ds, list(ds.classes)
    if name == "tiny-imagenet":
        root = os.path.join(data_dir, "tiny-imagenet-200")
        sub = "train" if train else "val_sorted"
        path = os.path.join(root, sub)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"{path} not found - run:  python prepare_data.py --dataset tiny-imagenet")
        ds = datasets.ImageFolder(path, transform=tf)
        return ds, _tiny_class_names(root, ds.classes)
    if name == "flowers102":
        if train:
            ds = ConcatDataset([datasets.Flowers102(data_dir, split=s, download=True, transform=tf)
                                for s in ("train", "val")])
        else:
            ds = datasets.Flowers102(data_dir, split="test", download=True, transform=tf)
        return ds, [f"flower_{i}" for i in range(102)]
    raise ValueError(f"unknown dataset {name}")


def _subset(ds, n, seed):
    if not n or n >= len(ds):
        return ds
    g = torch.Generator().manual_seed(seed)
    return Subset(ds, torch.randperm(len(ds), generator=g)[:n].tolist())


def make_loader(ds, batch_size, shuffle, workers):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
                      drop_last=False)


def get_train_loader(name, data_dir, batch_size, workers=4, hflip=True, subset=None, seed=0):
    ds, classes = get_dataset(name, data_dir, train=True, hflip=hflip)
    return make_loader(_subset(ds, subset, seed), batch_size, True, workers), classes


def get_test_loader(name, data_dir, batch_size, workers=4, subset=None, seed=0):
    """Test loader is NOT shuffled, so every model sees images in the same order."""
    ds, classes = get_dataset(name, data_dir, train=False)
    return make_loader(_subset(ds, subset, seed), batch_size, False, workers), classes
