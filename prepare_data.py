"""
Download / prepare datasets.

    python prepare_data.py --dataset cifar10          # ~170 MB, automatic
    python prepare_data.py --dataset tiny-imagenet    # ~240 MB zip, + re-organises val/
    python prepare_data.py --dataset all

Tiny-ImageNet's val/ folder is flat (val/images/*.JPEG + val_annotations.txt).
This script builds val_sorted/<wnid>/<image>.JPEG so torchvision's ImageFolder
can read it with the same class order as train/.
"""
import argparse
import os
import shutil
import urllib.request
import zipfile

from torchvision import datasets

TINY_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"


def _progress(block_num, block_size, total):
    done = block_num * block_size
    if total > 0:
        pct = min(100, done * 100 // total)
        print(f"\r  downloading... {pct:3d}% ({done / 1e6:.0f}/{total / 1e6:.0f} MB)", end="", flush=True)


def prepare_cifar(data_dir, name):
    cls = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
    cls(data_dir, train=True, download=True)
    cls(data_dir, train=False, download=True)
    print(f"[ok] {name} ready in {data_dir}")


def prepare_tiny(data_dir):
    root = os.path.join(data_dir, "tiny-imagenet-200")
    zip_path = os.path.join(data_dir, "tiny-imagenet-200.zip")
    if not os.path.isdir(os.path.join(root, "train")):
        if not os.path.exists(zip_path):
            print(f"Downloading Tiny-ImageNet from {TINY_URL}")
            urllib.request.urlretrieve(TINY_URL, zip_path, _progress)
            print()
        print("Extracting ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(data_dir)

    sorted_dir = os.path.join(root, "val_sorted")
    if os.path.isdir(sorted_dir) and len(os.listdir(sorted_dir)) == 200:
        print(f"[ok] tiny-imagenet already prepared in {root}")
        return
    print("Re-organising validation set into class folders ...")
    ann = os.path.join(root, "val", "val_annotations.txt")
    with open(ann) as f:
        for line in f:
            img, wnid = line.split("\t")[:2]
            dst = os.path.join(sorted_dir, wnid)
            os.makedirs(dst, exist_ok=True)
            src = os.path.join(root, "val", "images", img)
            if not os.path.exists(os.path.join(dst, img)):
                shutil.copy2(src, dst)
    n_cls = len(os.listdir(sorted_dir))
    print(f"[ok] tiny-imagenet ready: {n_cls} classes in {sorted_dir}")


def prepare_flowers(data_dir):
    for split in ("train", "val", "test"):
        datasets.Flowers102(data_dir, split=split, download=True)
    print(f"[ok] flowers102 ready in {data_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10",
                    choices=["cifar10", "cifar100", "tiny-imagenet", "flowers102", "all"])
    ap.add_argument("--data_dir", default="./data")
    args = ap.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)

    todo = ["cifar10", "tiny-imagenet"] if args.dataset == "all" else [args.dataset]
    for name in todo:
        if name in ("cifar10", "cifar100"):
            prepare_cifar(args.data_dir, name)
        elif name == "tiny-imagenet":
            prepare_tiny(args.data_dir)
        elif name == "flowers102":
            prepare_flowers(args.data_dir)
