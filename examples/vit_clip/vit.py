"""CLIP ViT-B/32 setting of the paper: model, the four vision tasks, fixed heads, experts.

Recipe (as in the paper's experiments):
  * model: timm ``vit_base_patch32_clip_224.openai`` (12 blocks, width 768), one linear 10-way head per task.
  * tasks: CIFAR-10, STL-10, Imagenette (val split used as test), EuroSAT RGB (fixed seeded 80/20 split,
    seed 42, identical for every run). CLIP normalisation, 224 px; training uses RandomResizedCrop + flip.
  * fixed heads (``heads.pt``): trained once on the frozen base, 100 AdamW steps (see ``train.py --heads``),
    shared by expert, base and every merge.
  * merge sites: ``blocks[l].mlp.fc2`` in the last 1 / 4 / 12 blocks; experts fine-tune only those.
"""

import os

import torch
from torch.utils.data import DataLoader, Subset, random_split

MODEL_NAME = "vit_base_patch32_clip_224.openai"
TASKS = ["CIFAR-10", "STL-10", "Imagenette", "EuroSAT"]
N_CLASSES, IMG_SIZE = 10, 224
HEADS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heads.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BLOCKS = {1: [11], 4: [8, 9, 10, 11], 12: list(range(12))}


def sites(depth):
    return [f"blocks.{b}.mlp.fc2" for b in BLOCKS[depth]]


def load_base():
    import timm

    m = timm.create_model(MODEL_NAME, pretrained=True, num_classes=N_CLASSES).to(DEVICE).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    for mod in m.modules():  # math attention: same function, supports forward-mode AD (linearised OSP)
        if hasattr(mod, "fused_attn"):
            mod.fused_attn = False
    return m


def transform(augment):
    from torchvision import transforms

    mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
    ops = [transforms.Resize(IMG_SIZE), transforms.CenterCrop(IMG_SIZE)]
    if augment:
        ops = [transforms.RandomResizedCrop(IMG_SIZE), transforms.RandomHorizontalFlip()]
    return transforms.Compose([*ops, transforms.ToTensor(), transforms.Normalize(mean, std)])


def datasets(root, train_augment=True):
    """([train sets], [test sets]) in TASKS order."""
    from torchvision import datasets as D

    os.makedirs(root, exist_ok=True)
    tr, te = transform(train_augment), transform(False)
    train = [
        D.CIFAR10(root, train=True, download=True, transform=tr),
        D.STL10(root, split="train", download=True, transform=tr),
        D.Imagenette(root, split="train", size="full", download=not _has(root, "imagenette2"), transform=tr),
    ]
    test = [
        D.CIFAR10(root, train=False, download=True, transform=te),
        D.STL10(root, split="test", download=True, transform=te),
        D.Imagenette(root, split="val", size="full", download=False, transform=te),
    ]
    euro = D.EuroSAT(root, download=True, transform=te)
    n_tr = int(0.8 * len(euro))
    e_tr, e_te = random_split(euro, [n_tr, len(euro) - n_tr], generator=torch.Generator().manual_seed(42))
    train.append(Subset(D.EuroSAT(root, download=False, transform=tr), e_tr.indices))
    test.append(e_te)
    return train, test


def _has(root, name):
    return os.path.isdir(os.path.join(root, name))


def load_heads():
    """{task: (W (10, 768), b (10,))} -- the fixed heads used in the paper."""
    h = torch.load(HEADS, map_location=DEVICE)
    return {t: (h[t]["weight"], h[t]["bias"]) for t in TASKS}


def logits(model, x, head):
    """Logits of ``x`` through ``head = (W, b)``; equals ``model(x)`` with that head installed."""
    return torch.nn.functional.linear(model.forward_head(model.forward_features(x), pre_logits=True), *head)


@torch.no_grad()
def install_head(model, W, b):
    model.head.weight.copy_(W)
    model.head.bias.copy_(b)


def expert_path(root, seed, depth, task):
    return os.path.join(root, "experts", f"seed{seed}", f"depth{depth}", f"{task.lower().replace('-', '_')}.pt")


@torch.no_grad()
def accuracy(model, ds, head, batch=256, workers=8):
    install_head(model, *head)
    correct = total = 0
    for x, y in DataLoader(ds, batch_size=batch, num_workers=workers):
        correct += (model(x.to(DEVICE)).argmax(1).cpu() == y).sum().item()
        total += len(y)
    return correct / total
