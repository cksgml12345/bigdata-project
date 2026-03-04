#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class PairDataset(Dataset):
    def __init__(self, input_dir: Path, target_dir: Path) -> None:
        self.items: list[tuple[Path, Path]] = []
        target_map = {p.stem: p for p in target_dir.glob("*") if p.suffix.lower() in VALID_EXTS}
        for p in sorted(input_dir.glob("*")):
            if p.suffix.lower() not in VALID_EXTS:
                continue
            if p.stem in target_map:
                self.items.append((p, target_map[p.stem]))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        in_path, tgt_path = self.items[idx]
        x = cv2.imread(str(in_path), cv2.IMREAD_GRAYSCALE)
        y = cv2.imread(str(tgt_path), cv2.IMREAD_GRAYSCALE)
        x = cv2.resize(x, (512, 512))
        y = cv2.resize(y, (512, 512))
        x_t = torch.from_numpy(x).float().unsqueeze(0) / 255.0
        y_t = torch.from_numpy(y).float().unsqueeze(0) / 255.0
        return x_t, y_t


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetSmall(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.down1 = ConvBlock(1, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = ConvBlock(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(64, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ConvBlock(64, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        b = self.bottleneck(self.pool2(d2))

        u2 = self.up2(b)
        u2 = torch.cat([u2, d2], dim=1)
        u2 = self.dec2(u2)

        u1 = self.up1(u2)
        u1 = torch.cat([u1, d1], dim=1)
        u1 = self.dec1(u1)

        return torch.sigmoid(self.out(u1))


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PairDataset(args.input_dir, args.target_dir)
    if len(dataset) == 0:
        raise ValueError("No paired samples found. Match file stems between input_dir and target_dir.")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = UNetSmall().to(device)
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = criterion(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"epoch={epoch} loss={total/len(loader):.6f}")

    args.weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.weights)
    print(f"Saved weights: {args.weights}")


def infer(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetSmall().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in args.input_dir.glob("*") if p.suffix.lower() in VALID_EXTS)

    with torch.no_grad():
        for p in images:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            h, w = img.shape
            x = cv2.resize(img, (512, 512))
            x_t = torch.from_numpy(x).float().unsqueeze(0).unsqueeze(0).to(device) / 255.0
            y_t = model(x_t).squeeze().cpu().numpy()
            y = (y_t * 255.0).clip(0, 255).astype("uint8")
            y = cv2.resize(y, (w, h))
            cv2.imwrite(str(args.output_dir / f"{p.stem}.png"), y)

    print(f"Saved predictions: {args.output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optional U-Net experiment for document enhancement")
    sub = parser.add_subparsers(dest="mode", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--input-dir", type=Path, required=True, help="Noisy/Raw images")
    tr.add_argument("--target-dir", type=Path, required=True, help="Clean target images")
    tr.add_argument("--weights", type=Path, default=Path("models/unet_small.pt"))
    tr.add_argument("--epochs", type=int, default=5)
    tr.add_argument("--batch-size", type=int, default=2)
    tr.add_argument("--lr", type=float, default=1e-3)

    inf = sub.add_parser("infer")
    inf.add_argument("--input-dir", type=Path, required=True)
    inf.add_argument("--weights", type=Path, default=Path("models/unet_small.pt"))
    inf.add_argument("--output-dir", type=Path, default=Path("data/processed_unet"))

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        train(args)
    elif args.mode == "infer":
        infer(args)


if __name__ == "__main__":
    main()
