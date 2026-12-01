import argparse
import os
import random

import lpips
import numpy as np
import torch
import torch.nn.functional as nnF
import torchvision.transforms.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision.utils import save_image

try:  # run as a package: python -m <package>.train
    from .degradations import (
        COND_DIM,
        Degradation,
        apply_degradation,
        sample_degradation,
    )
    from .model import UpscaleModel
except ImportError:  # run as a plain script: python train.py
    from degradations import (
        COND_DIM,
        Degradation,
        apply_degradation,
        sample_degradation,
    )
    from model import UpscaleModel

IS_DISTRIBUTED = "LOCAL_RANK" in os.environ and torch.accelerator.is_available()

if IS_DISTRIBUTED:
    LOCAL_RANK = int(os.environ["LOCAL_RANK"])  # device ID of GPU executing this script
    RANK = int(os.environ["RANK"])
    IS_MASTER = RANK == 0

    torch.cuda.set_device(LOCAL_RANK)
    device = torch.device(f"cuda:{LOCAL_RANK}")

    torch.distributed.init_process_group(
        backend="nccl",  # GPU communication backend, nccl not supported on Windows
    )
else:
    RANK = 0
    IS_MASTER = True
    device = (
        torch.accelerator.current_accelerator().type
        if torch.accelerator.is_available()
        else "cpu"
    )

# Ablation: when True the degradation vector is replaced by zeros in training AND
# evaluation, i.e. the same network trained without any conditioning information.
NO_COND = False

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")
_T = getattr(Image, "Transpose", Image)

# Fixed "medium" degradation used for the degraded validation set, so numbers are
# comparable from run to run and the cond ablation is easy to read.
VAL_DEGRADATION = Degradation(blur_sigma=1.2, noise_sigma=8.0, jpeg_quality=60)


class Div2kDataset(Dataset):
    """
    mode="train":        random HR crops; LR is synthesised on the fly with a random
                         degradation. Returns (lr, hr, cond), each with a leading
                         `patches_per_image` dimension.
    mode="val_clean":    official DIV2K bicubic LR image, cond = zeros.
    mode="val_degraded": LR synthesised from the HR image with VAL_DEGRADATION
                         (seeded noise), cond = the matching vector.
    """

    def __init__(
        self,
        hr_dir,
        lr_dir=None,
        scale_factor=4,
        mode="train",
        patch_size=48,
        patches_per_image=8,
        max_size: int | None = None,
        degrade_prob=0.5,
        val_seed=1234,
    ):
        assert mode in ("train", "val_clean", "val_degraded")
        self.hr_dir = hr_dir
        self.lr_dir = lr_dir
        self.scale = scale_factor
        self.mode = mode
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.degrade_prob = degrade_prob
        self.val_seed = val_seed

        hr_files = [
            f for f in sorted(os.listdir(hr_dir)) if f.lower().endswith(IMAGE_EXTS)
        ]
        self.lr_files = None
        if mode == "val_clean":
            assert lr_dir is not None, "val_clean needs lr_dir"
            lr_by_id = {
                os.path.splitext(f)[0].split("x")[0]: f
                for f in sorted(os.listdir(lr_dir))
                if f.lower().endswith(IMAGE_EXTS)
            }
            hr_files = [f for f in hr_files if os.path.splitext(f)[0] in lr_by_id]
            self.lr_files = [lr_by_id[os.path.splitext(f)[0]] for f in hr_files]

        if max_size is not None:
            hr_files = hr_files[:max_size]
            if self.lr_files is not None:
                self.lr_files = self.lr_files[:max_size]
        self.hr_files = hr_files
        assert len(self.hr_files) > 0, f"no images found in {hr_dir}"

    def __len__(self):
        return len(self.hr_files)

    @staticmethod
    def _augment(img: Image.Image) -> Image.Image:
        """Random flip / 90-degree rotation of the HR patch (before degrading)."""
        if random.random() < 0.5:
            img = img.transpose(_T.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            img = img.transpose(_T.FLIP_TOP_BOTTOM)
        k = random.randint(0, 3)
        if k:
            img = img.transpose([None, _T.ROTATE_90, _T.ROTATE_180, _T.ROTATE_270][k])
        return img

    def __getitem__(self, idx):
        hr_image = Image.open(os.path.join(self.hr_dir, self.hr_files[idx])).convert(
            "RGB"
        )

        if self.mode == "train":
            hp = self.patch_size * self.scale
            width, height = hr_image.size
            lrs, hrs, conds = [], [], []
            # several crops per (expensive) full-image decode
            for _ in range(self.patches_per_image):
                x = random.randint(0, width - hp)
                y = random.randint(0, height - hp)
                patch = self._augment(hr_image.crop((x, y, x + hp, y + hp)))
                deg = sample_degradation(self.degrade_prob)
                lr_patch = apply_degradation(patch, self.scale, deg)
                lrs.append(F.to_tensor(lr_patch))
                hrs.append(F.to_tensor(patch))
                conds.append(torch.from_numpy(deg.to_cond()))
            return torch.stack(lrs), torch.stack(hrs), torch.stack(conds)

        if self.mode == "val_clean":
            lr_image = Image.open(
                os.path.join(self.lr_dir, self.lr_files[idx])
            ).convert("RGB")
            cond = torch.zeros(COND_DIM)
        else:  # val_degraded
            lr_image = apply_degradation(
                hr_image,
                self.scale,
                VAL_DEGRADATION,
                np_rng=np.random.default_rng(self.val_seed + idx),
            )
            cond = torch.from_numpy(VAL_DEGRADATION.to_cond())

        return F.to_tensor(lr_image), F.to_tensor(hr_image), cond


def get_datasets(args, scale_factor):
    train_hr = "datasets/DIV2K_train_HR"
    valid_hr = "datasets/DIV2K_valid_HR"
    valid_lr = f"datasets/DIV2K_valid_LR_bicubic/X{scale_factor}"

    training_data = Div2kDataset(
        train_hr,
        scale_factor=scale_factor,
        mode="train",
        patch_size=args.patch_size,
        patches_per_image=args.patches_per_image,
        degrade_prob=args.degrade_prob,
    )
    val_clean = Div2kDataset(
        valid_hr,
        lr_dir=valid_lr,
        scale_factor=scale_factor,
        mode="val_clean",
        max_size=args.num_validations,
    )
    val_degraded = Div2kDataset(
        valid_hr,
        scale_factor=scale_factor,
        mode="val_degraded",
        max_size=args.num_validations,
    )
    return training_data, val_clean, val_degraded


def make_loaders(args, scale_factor):
    training_data, val_clean, val_degraded = get_datasets(args, scale_factor)

    train_sampler = (
        DistributedSampler(training_data, shuffle=True) if IS_DISTRIBUTED else None
    )
    train_dataloader = DataLoader(
        dataset=training_data,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        drop_last=True,
    )

    def val_loader(ds):
        return DataLoader(
            ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True
        )

    return train_dataloader, {
        "clean": val_loader(val_clean),
        "degraded": val_loader(val_degraded),
    }


# ---------------------------------------------------------------- metrics
def rgb_to_y(img):
    """(B, 3, H, W) in [0, 1] -> (B, 1, H, W) BT.601 luma, as used by SR benchmarks."""
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    return (16.0 + 65.481 * r + 128.553 * g + 24.966 * b) / 255.0


def psnr_y(pred, target, shave):
    """PSNR on the Y channel with `shave` border pixels removed (scale factor, by convention)."""
    pred_y = rgb_to_y(pred.clamp(0, 1))
    target_y = rgb_to_y(target)
    if shave > 0:
        pred_y = pred_y[..., shave:-shave, shave:-shave]
        target_y = target_y[..., shave:-shave, shave:-shave]
    mse = ((pred_y - target_y) ** 2).mean().item()
    return float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))


def lpips_patched(pred, target, loss_fn_lpips, patch_size):
    """Mean LPIPS over patch_size tiles (keeps memory bounded on 2K images)."""
    _, _, height, width = pred.shape
    total = patches = 0
    for x_pixel in range(0, width, patch_size):
        for y_pixel in range(0, height, patch_size):
            p = pred[:, :, y_pixel : y_pixel + patch_size, x_pixel : x_pixel + patch_size]
            t = target[:, :, y_pixel : y_pixel + patch_size, x_pixel : x_pixel + patch_size]
            total += loss_fn_lpips(p * 2 - 1, t * 2 - 1).mean().item()
            patches += 1
    return total / patches


# ---------------------------------------------------------------- loops
def train_loop(
    dataloader: DataLoader,
    model: nn.Module,
    loss_fn_lpips: lpips.LPIPS,
    loss_fn_pixel,
    optimizer,
    scheduler,
    epoch,
    lpips_weight,
):
    if isinstance(dataloader.sampler, DistributedSampler):
        dataloader.sampler.set_epoch(epoch)

    num_batches = len(dataloader)
    model.train()
    for batch, (X, y, cond) in enumerate(dataloader):
        # (B, patches_per_image, ...) -> (B * patches_per_image, ...)
        X = X.to(device, non_blocking=True).flatten(0, 1)
        y = y.to(device, non_blocking=True).flatten(0, 1)
        cond = cond.to(device, non_blocking=True).flatten(0, 1)
        if NO_COND:
            cond = torch.zeros_like(cond)
        pred = model(X, cond)

        loss_pixel = loss_fn_pixel(pred, y)
        loss_lpips = loss_fn_lpips(pred * 2 - 1, y * 2 - 1).mean()
        loss_combined = loss_pixel + lpips_weight * loss_lpips

        optimizer.zero_grad(set_to_none=True)
        loss_combined.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if IS_MASTER and batch % 20 == 0:
            print(
                f"[{batch:>4d}/{num_batches:>4d}] "
                f"L1: {loss_pixel.item():.5f}  LPIPS: {loss_lpips.item():.4f}  "
                f"total: {loss_combined.item():.5f}  lr: {scheduler.get_last_lr()[0]:.2e}"
            )


def evaluate(
    dataloader: DataLoader,
    model: nn.Module,
    loss_fn_lpips: lpips.LPIPS,
    scale_factor: int,
    use_cond: bool = True,
    patch_size: int = 256,
    sample_dir: str | None = None,
    sample_tag: str = "",
    num_samples: int = 3,
):
    """Returns {"bicubic": (lpips[], psnr[]), "model": (lpips[], psnr[])}."""
    model.eval()
    scores = {"bicubic": ([], []), "model": ([], [])}

    with torch.no_grad():
        for i, (X, y, cond) in enumerate(dataloader):
            X, y, cond = X.to(device), y.to(device), cond.to(device)
            if NO_COND:
                cond = torch.zeros_like(cond)

            pred = model(X, cond if use_cond else None).clamp(0, 1)
            bicubic = nnF.interpolate(
                X, scale_factor=scale_factor, mode="bicubic", align_corners=False
            ).clamp(0, 1)

            # guard against off-by-a-few-pixels size mismatches
            h = min(pred.shape[-2], y.shape[-2])
            w = min(pred.shape[-1], y.shape[-1])
            pred, bicubic, y = pred[..., :h, :w], bicubic[..., :h, :w], y[..., :h, :w]

            for name, out in (("bicubic", bicubic), ("model", pred)):
                scores[name][0].append(lpips_patched(out, y, loss_fn_lpips, patch_size))
                scores[name][1].append(psnr_y(out, y, shave=scale_factor))

            if sample_dir is not None and i < num_samples:
                # centre crop: bicubic | model | ground truth
                c = min(256, h, w)
                top, left = (h - c) // 2, (w - c) // 2
                tiles = [t[0, :, top : top + c, left : left + c] for t in (bicubic, pred, y)]
                os.makedirs(sample_dir, exist_ok=True)
                save_image(
                    torch.cat(tiles, dim=2),
                    os.path.join(sample_dir, f"{sample_tag}_{i:02d}.png"),
                )

    return scores


def _fmt(vals):
    return f"{np.mean(vals):.4f} +/- {np.std(vals):.4f}"


def _fmt_db(vals):
    return f"{np.mean(vals):.2f} +/- {np.std(vals):.2f} dB"


def run_validation(model, loaders, loss_fn_lpips, scale_factor, tag, sample_dir=None):
    rows = []
    for set_name, loader in loaders.items():
        res = evaluate(
            loader,
            model,
            loss_fn_lpips,
            scale_factor,
            use_cond=True,
            sample_dir=sample_dir,
            sample_tag=f"{tag}_{set_name}",
        )
        rows.append((set_name, "bicubic", res["bicubic"]))
        rows.append((set_name, "model", res["model"]))
        if set_name == "degraded":
            # ablation: does the model actually use the conditioning vector?
            res0 = evaluate(
                loader, model, loss_fn_lpips, scale_factor, use_cond=False
            )
            rows.append((set_name, "model (cond=0)", res0["model"]))

    n = len(next(iter(loaders.values())))
    print(f"\nValidation [{tag}] ({n} images per set, PSNR on Y channel)")
    print(f"{'set':<9} {'method':<16} {'LPIPS (lower better)':<24} PSNR-Y")
    for set_name, method, (l, p) in rows:
        print(f"{set_name:<9} {method:<16} {_fmt(l):<24} {_fmt_db(p)}")
    print()


def save_model(model, file_path, file_name):
    os.makedirs(file_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(file_path, file_name))


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train and validate the upscaler")
    parser.add_argument(
        "-s",
        "--skip",
        action="store_true",
        help="Skip saving sample comparison images (bicubic | model | ground truth)",
    )
    parser.add_argument(
        "-nv",
        "--num-validations",
        type=int,
        default=20,
        help="Number of validation images per validation set (default: 20)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducible runs"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8, help="Images per batch")
    parser.add_argument(
        "--patches-per-image", type=int, default=8, help="Random crops per image load"
    )
    parser.add_argument("--patch-size", type=int, default=48, help="LR patch size")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--lpips-weight",
        type=float,
        default=0.05,
        help="Weight of the LPIPS term relative to L1",
    )
    parser.add_argument(
        "--degrade-prob",
        type=float,
        default=0.5,
        help="Chance that each of blur / noise / JPEG is applied to a training patch",
    )
    parser.add_argument(
        "--eval-every", type=int, default=10, help="Validate every N epochs"
    )
    parser.add_argument("--out-dir", default="outputs", help="Where sample images go")
    parser.add_argument(
        "--arch",
        choices=["fsrcnn", "resnet"],
        default="fsrcnn",
        help="fsrcnn: original stack. resnet: residual blocks (--d channels, --m blocks)",
    )
    parser.add_argument("--d", type=int, default=56, help="Feature channels")
    parser.add_argument(
        "--s", type=int, default=16, help="Shrunk channels in mapping (fsrcnn only)"
    )
    parser.add_argument(
        "--m", type=int, default=4, help="Mapping layers (fsrcnn) or blocks (resnet)"
    )
    parser.add_argument(
        "--base",
        choices=["bilinear", "bicubic"],
        default="bilinear",
        help="Interpolation of the skip path the network adds a residual to",
    )
    parser.add_argument(
        "--no-cond",
        action="store_true",
        help="Ablation: train and evaluate with the degradation vector zeroed",
    )
    parser.add_argument(
        "--name",
        default="fsrcnn",
        help="Run name: weights go to models/<name>.pth, samples to <out-dir>/<name>/",
    )
    args = parser.parse_args()
    if args.num_validations < 1:
        parser.error("--num-validations must be at least 1")
    return args


def __main__():
    global NO_COND
    args = parse_arguments()
    NO_COND = args.no_cond
    set_random_seed(args.seed + RANK)  # different crops / noise on each GPU
    scale_factor = 4

    train_dataloader, val_loaders = make_loaders(args, scale_factor)

    if IS_DISTRIBUTED and IS_MASTER:
        print("Using distributed multi-GPU environment")
    print(f"Using {device} device")

    model = UpscaleModel(
        d=args.d,
        s=args.s,
        m=args.m,
        scale_factor=scale_factor,
        cond_dim=COND_DIM,
        base=args.base,
        arch=args.arch,
    ).to(device)
    if IS_DISTRIBUTED:
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = DDP(model, device_ids=[LOCAL_RANK], output_device=LOCAL_RANK)
    raw_model = model.module if IS_DISTRIBUTED else model  # DDP weights live in .module

    loss_fn_vgg = lpips.LPIPS(net="vgg").to(device)
    loss_fn_vgg.eval()
    for p in loss_fn_vgg.parameters():
        p.requires_grad_(False)  # the loss network is fixed
    loss_fn_pixel = nn.L1Loss().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    total_steps = args.epochs * len(train_dataloader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-5
    )
    sample_dir = None if args.skip else os.path.join(args.out_dir, args.name)
    if IS_MASTER:
        print(
            f"{len(train_dataloader)} steps/epoch, {total_steps} total steps, "
            f"{args.batch_size * args.patches_per_image} patches/step"
        )
        # sanity check + reference point before any training
        run_validation(raw_model, val_loaders, loss_fn_vgg, scale_factor, "epoch 0")

    for t in range(args.epochs):
        if IS_MASTER:
            print(f"Epoch {t + 1}/{args.epochs}\n-------------------------------")
        train_loop(
            train_dataloader,
            model,
            loss_fn_vgg,
            loss_fn_pixel,
            optimizer,
            scheduler,
            epoch=t,
            lpips_weight=args.lpips_weight,
        )
        last = t == args.epochs - 1
        if IS_MASTER and ((t + 1) % args.eval_every == 0) and not last:
            run_validation(
                raw_model, val_loaders, loss_fn_vgg, scale_factor, f"epoch {t + 1}"
            )
            save_model(raw_model, "models", f"{args.name}.pth")

    if IS_MASTER:
        save_model(raw_model, "models", f"{args.name}.pth")
        run_validation(
            raw_model,
            val_loaders,
            loss_fn_vgg,
            scale_factor,
            "final",
            sample_dir=sample_dir,
        )
        if sample_dir:
            print(f"Sample images (bicubic | model | ground truth) saved to {sample_dir}/")

    if IS_DISTRIBUTED:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    __main__()
