#!/usr/bin/env python3
"""
Phase 4 · H3 Step 1: Multi-Encoder WSI Feature Extraction
==========================================================
Extracts WSI slide-level features with four encoders for the same
slides already downloaded (Phase-2 subset, n ≈ 35):

  1. ResNet50-ImageNet  → already done (wsi_features.npz), skipped
  2. ResNet50-RandomInit → new: weights=None, same pipeline
  3. MUSK (ms_aug=True) → 2048-dim; loads from local safetensors
  4. TITAN (CONCH v1.5 + slide encoder, Nature Med 2025) → 768-dim

Outputs:
  experiments/features/wsi_features_random.npz   (N, 2048)
  experiments/features/wsi_features_musk.npz     (N, 2048)
  experiments/features/wsi_features_titan.npz    (N, 768)

Usage:
  conda run -n pca4 python experiments/phase4_h3_encoder_features.py --encoder titan
  conda run -n pca4 python experiments/phase4_h3_encoder_features.py --encoder musk
  conda run -n pca4 python experiments/phase4_h3_encoder_features.py --encoder random
  conda run -n pca4 python experiments/phase4_h3_encoder_features.py --encoder all
"""

import argparse, json, sys, warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

warnings.filterwarnings("ignore")

ROOT         = Path(__file__).resolve().parents[1]
MUSK_ROOT    = ROOT / "MUSK"
TITAN_DIR    = ROOT / "titan" / "extracted" / "titan"
WSI_DIR      = Path("/Users/sh01840ml/Desktop/PCa/data/TCGA-PRAD/WSI")
FEATURES_DIR = ROOT / "experiments" / "features"
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

TILE_SIZE        = 256
TITAN_TILE_SIZE  = 512   # CONCH v1.5 was trained on 512×512 patches at 20x
MAX_TILES        = 200
TISSUE_THRESHOLD = 0.5
BATCH_SIZE       = 32


# ── ResNet50 extractor (pretrained or random init) ─────────────────────────────
def build_resnet50(pretrained: bool, device: torch.device) -> nn.Module:
    if pretrained:
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    else:
        model = models.resnet50(weights=None)
    model = nn.Sequential(*list(model.children())[:-1])
    model.eval().to(device)
    return model


RESNET_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ── MUSK extractor ─────────────────────────────────────────────────────────────
def build_musk(device: torch.device):
    sys.path.insert(0, str(MUSK_ROOT))
    import musk.modeling  # registers musk_large_patch16_384 with timm
    from timm.models import create_model
    from musk import utils as musk_utils

    model_ckpt = MUSK_ROOT / "musk" / "models" / "musk_model" / "model.safetensors"
    if not model_ckpt.exists():
        raise FileNotFoundError(
            f"MUSK weights not found: {model_ckpt}\n"
            "Download from https://huggingface.co/xiangjx/musk"
        )

    model = create_model("musk_large_patch16_384").eval()
    musk_utils.load_model_and_may_interpolate(str(model_ckpt), model, "model|module", "")

    # Use float16 only on CUDA; float32 elsewhere (MPS/CPU)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model.to(device, dtype=dtype)
    model.eval()
    return model, dtype


from timm.data.constants import IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD

MUSK_TRANSFORM = transforms.Compose([
    transforms.Resize(384, interpolation=3, antialias=True),
    transforms.CenterCrop((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_INCEPTION_MEAN,
                         std=IMAGENET_INCEPTION_STD),
])


# ── Tissue detection (shared with phase2_wsi_preprocessing.py) ─────────────────
def build_tissue_mask(slide):
    mask_level = slide.level_count - 1
    thumb = slide.read_region((0, 0), mask_level,
                               slide.level_dimensions[mask_level])
    gray  = np.array(thumb.convert("L"))
    _, binary = cv2.threshold(gray, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return binary.astype(bool), mask_level


def get_20x_level(slide):
    try:
        mpp_x = float(slide.properties.get("openslide.mpp-x", 0) or 0)
    except (TypeError, ValueError):
        mpp_x = 0.0
    if mpp_x > 0:
        best_level, best_diff = 0, 1e9
        for lvl in range(slide.level_count):
            diff = abs(mpp_x * slide.level_downsamples[lvl] - 0.50)
            if diff < best_diff:
                best_diff = diff
                best_level = lvl
        return best_level
    if slide.level_count > 1 and abs(slide.level_downsamples[1] - 2.0) < 0.2:
        return 1
    return 0


def get_tissue_tile_coords(slide, tissue_mask, mask_level, wsi_level):
    W_wsi, H_wsi = slide.level_dimensions[wsi_level]
    ds_mask = slide.level_downsamples[mask_level]
    ds_wsi  = slide.level_downsamples[wsi_level]
    mh, mw  = tissue_mask.shape
    coords  = []
    for y in range(0, H_wsi - TILE_SIZE + 1, TILE_SIZE):
        for x in range(0, W_wsi - TILE_SIZE + 1, TILE_SIZE):
            x0, y0 = int(x * ds_wsi), int(y * ds_wsi)
            mx_lo = min(int(x0 / ds_mask), mw - 1)
            my_lo = min(int(y0 / ds_mask), mh - 1)
            mx_hi = min(int((x0 + TILE_SIZE * ds_wsi) / ds_mask), mw)
            my_hi = min(int((y0 + TILE_SIZE * ds_wsi) / ds_mask), mh)
            region = tissue_mask[my_lo:my_hi, mx_lo:mx_hi]
            if region.size > 0 and region.mean() >= TISSUE_THRESHOLD:
                coords.append((x0, y0))
    return coords


# ── Slide-level feature extraction ────────────────────────────────────────────
def extract_slide_resnet(svs_path, extractor, device):
    import openslide
    try:
        slide = openslide.OpenSlide(str(svs_path))
    except Exception as e:
        print(f"    [WARN] Cannot open {svs_path.name}: {e}")
        return None

    wsi_level = get_20x_level(slide)
    tissue_mask, mask_level = build_tissue_mask(slide)
    coords = get_tissue_tile_coords(slide, tissue_mask, mask_level, wsi_level)
    if not coords:
        print(f"    [WARN] No tissue tiles in {svs_path.name}")
        slide.close()
        return None

    rng = np.random.default_rng(42)
    if len(coords) > MAX_TILES:
        coords = [coords[i] for i in rng.choice(len(coords), MAX_TILES, replace=False)]

    all_feats, batch_imgs = [], []
    for i, (x0, y0) in enumerate(coords):
        tile = slide.read_region((x0, y0), wsi_level, (TILE_SIZE, TILE_SIZE)).convert("RGB")
        batch_imgs.append(RESNET_TRANSFORM(tile))
        if len(batch_imgs) == BATCH_SIZE or i == len(coords) - 1:
            batch = torch.stack(batch_imgs).to(device)
            with torch.no_grad():
                feats = extractor(batch).view(len(batch_imgs), -1).cpu().numpy()
            all_feats.append(feats)
            batch_imgs = []

    slide.close()
    return np.concatenate(all_feats, axis=0).mean(axis=0).astype(np.float32)


def extract_slide_musk(svs_path, model, dtype, device):
    import openslide
    try:
        slide = openslide.OpenSlide(str(svs_path))
    except Exception as e:
        print(f"    [WARN] Cannot open {svs_path.name}: {e}")
        return None

    wsi_level = get_20x_level(slide)
    tissue_mask, mask_level = build_tissue_mask(slide)
    coords = get_tissue_tile_coords(slide, tissue_mask, mask_level, wsi_level)
    if not coords:
        print(f"    [WARN] No tissue tiles in {svs_path.name}")
        slide.close()
        return None

    rng = np.random.default_rng(42)
    if len(coords) > MAX_TILES:
        coords = [coords[i] for i in rng.choice(len(coords), MAX_TILES, replace=False)]

    all_feats, batch_imgs = [], []
    for i, (x0, y0) in enumerate(coords):
        tile = slide.read_region((x0, y0), wsi_level, (TILE_SIZE, TILE_SIZE)).convert("RGB")
        batch_imgs.append(MUSK_TRANSFORM(tile))
        if len(batch_imgs) == BATCH_SIZE or i == len(coords) - 1:
            batch = torch.stack(batch_imgs).to(device, dtype=dtype)
            with torch.inference_mode():
                # ms_aug=True → 2048-dim (matches ResNet50 dim for fair PCA comparison)
                feats = model(image=batch, with_head=False,
                              out_norm=True, ms_aug=True)[0]
                feats = feats.float().cpu().numpy()
            all_feats.append(feats)
            batch_imgs = []

    slide.close()
    return np.concatenate(all_feats, axis=0).mean(axis=0).astype(np.float32)


# ── TITAN (CONCH v1.5 tile encoder + TITAN slide encoder, 768-dim) ────────────
def build_titan(device):
    """Load TITAN model from local extracted directory (no network needed)."""
    import json as _json
    from safetensors.torch import load_file as st_load

    titan_dir = str(TITAN_DIR)
    if titan_dir not in sys.path:
        sys.path.insert(0, titan_dir)

    from configuration_titan import (TitanConfig, TitanVisionConfig,
                                     ConchConfig, TitanTextConfig)
    from modeling_titan import Titan

    with open(TITAN_DIR / "config.json") as f:
        cfg_raw = _json.load(f)

    config = TitanConfig(
        vision_config=TitanVisionConfig(**cfg_raw["vision_config"]),
        text_config=TitanTextConfig(**cfg_raw["text_config"]),
        conch_config=ConchConfig(**cfg_raw["conch_config"]),
    )
    titan = Titan(config)
    state_dict = st_load(str(TITAN_DIR / "model.safetensors"))
    titan.load_state_dict(state_dict, strict=False)  # strict=False: text_encoder keys not in model
    titan.eval().to(device)

    print("  Loading CONCH v1.5 tile encoder (~1.2 GB)...")
    conch, eval_transform = titan.return_conch()
    conch.eval().to(device)
    return titan, conch, eval_transform


def get_tissue_tile_coords_titan(slide, tissue_mask, mask_level, wsi_level):
    """Tissue tile coordinates for TITAN_TILE_SIZE × TITAN_TILE_SIZE tiles."""
    W_wsi, H_wsi = slide.level_dimensions[wsi_level]
    ds_mask = slide.level_downsamples[mask_level]
    ds_wsi  = slide.level_downsamples[wsi_level]
    mh, mw  = tissue_mask.shape
    coords  = []
    for y in range(0, H_wsi - TITAN_TILE_SIZE + 1, TITAN_TILE_SIZE):
        for x in range(0, W_wsi - TITAN_TILE_SIZE + 1, TITAN_TILE_SIZE):
            x0, y0 = int(x * ds_wsi), int(y * ds_wsi)
            mx_lo = min(int(x0 / ds_mask), mw - 1)
            my_lo = min(int(y0 / ds_mask), mh - 1)
            mx_hi = min(int((x0 + TITAN_TILE_SIZE * ds_wsi) / ds_mask), mw)
            my_hi = min(int((y0 + TITAN_TILE_SIZE * ds_wsi) / ds_mask), mh)
            region = tissue_mask[my_lo:my_hi, mx_lo:mx_hi]
            if region.size > 0 and region.mean() >= TISSUE_THRESHOLD:
                coords.append((x0, y0))
    return coords


def extract_slide_titan(svs_path, titan_model, conch_model, eval_transform, device):
    """Extract 768-dim slide embedding via CONCH tiles + TITAN slide encoder."""
    import openslide
    try:
        slide = openslide.OpenSlide(str(svs_path))
    except Exception as e:
        print(f"    [WARN] Cannot open {svs_path.name}: {e}")
        return None

    wsi_level = get_20x_level(slide)
    tissue_mask, mask_level = build_tissue_mask(slide)
    coords = get_tissue_tile_coords_titan(slide, tissue_mask, mask_level, wsi_level)
    if not coords:
        print(f"    [WARN] No tissue tiles in {svs_path.name}")
        slide.close()
        return None

    rng = np.random.default_rng(42)
    if len(coords) > MAX_TILES:
        coords = [coords[i] for i in rng.choice(len(coords), MAX_TILES, replace=False)]

    ds_wsi = slide.level_downsamples[wsi_level]
    patch_size_lv0 = int(TITAN_TILE_SIZE * ds_wsi)

    all_feats, coord_list, batch_imgs = [], [], []
    for i, (x0, y0) in enumerate(coords):
        tile = slide.read_region((x0, y0), wsi_level,
                                 (TITAN_TILE_SIZE, TITAN_TILE_SIZE)).convert("RGB")
        batch_imgs.append(eval_transform(tile))
        coord_list.append([x0, y0])
        if len(batch_imgs) == BATCH_SIZE or i == len(coords) - 1:
            batch = torch.stack(batch_imgs).to(device)
            with torch.inference_mode():
                feats = conch_model(batch).float().cpu()   # (B, 768)
            all_feats.extend(feats.unbind(0))
            batch_imgs = []

    slide.close()
    if not all_feats:
        return None

    patch_features = torch.stack(all_feats).unsqueeze(0)                      # (1, N, 768)
    patch_coords   = torch.tensor(coord_list, dtype=torch.long).unsqueeze(0)  # (1, N, 2)

    with torch.inference_mode():
        slide_emb = titan_model.encode_slide_from_patch_features(
            patch_features.to(device),
            patch_coords.to(device),
            patch_size_lv0,
        )  # (1, 768)

    return slide_emb.squeeze(0).float().cpu().numpy()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["random", "musk", "titan", "all"],
                        default="all", help="Which encoder(s) to extract")
    args = parser.parse_args()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Load selected patient → SVS mapping
    sample_path = FEATURES_DIR / "selected_patients.json"
    selected = json.load(open(sample_path)) if sample_path.exists() else None

    svs_files = sorted(WSI_DIR.glob("*.svs"))
    pid2svs: dict[str, Path] = {}
    for svs in svs_files:
        parts   = svs.stem.split("-")
        case_id = "-".join(parts[:3])
        if case_id not in pid2svs or "DX1" in svs.name.upper():
            pid2svs[case_id] = svs

    to_process = ({pid: pid2svs[pid] for pid in selected if pid in pid2svs}
                  if selected else pid2svs)
    print(f"Slides to process: {len(to_process)}")

    def _save(case_ids, features, fname):
        out = FEATURES_DIR / fname
        np.savez(out, case_ids=np.array(case_ids, dtype=str),
                 features=np.stack(features))
        print(f"Saved → {out}  shape={np.stack(features).shape}")

    # ── Random-init ResNet50 ───────────────────────────────────────────────────
    if args.encoder in ("random", "all"):
        out_path = FEATURES_DIR / "wsi_features_random.npz"
        if out_path.exists():
            print(f"\n[SKIP] {out_path.name} already exists.")
        else:
            print("\n" + "="*60)
            print("  Encoder: ResNet50-RandomInit (no pretrained weights)")
            print("="*60)
            extractor = build_resnet50(pretrained=False, device=device)
            case_ids, features = [], []
            for i, (pid, svs_path) in enumerate(to_process.items(), 1):
                print(f"[{i:3d}/{len(to_process)}] {pid}")
                feat = extract_slide_resnet(svs_path, extractor, device)
                if feat is not None:
                    case_ids.append(pid)
                    features.append(feat)
            if features:
                _save(case_ids, features, "wsi_features_random.npz")

    # ── MUSK ──────────────────────────────────────────────────────────────────
    if args.encoder in ("musk", "all"):
        out_path = FEATURES_DIR / "wsi_features_musk.npz"
        if out_path.exists():
            print(f"\n[SKIP] {out_path.name} already exists.")
        else:
            print("\n" + "="*60)
            print("  Encoder: MUSK (ms_aug=True, 2048-dim)")
            print("="*60)
            model, dtype = build_musk(device)
            case_ids, features = [], []
            for i, (pid, svs_path) in enumerate(to_process.items(), 1):
                print(f"[{i:3d}/{len(to_process)}] {pid}")
                feat = extract_slide_musk(svs_path, model, dtype, device)
                if feat is not None:
                    case_ids.append(pid)
                    features.append(feat)
            if features:
                _save(case_ids, features, "wsi_features_musk.npz")

    # ── TITAN ─────────────────────────────────────────────────────────────────
    if args.encoder in ("titan", "all"):
        out_path = FEATURES_DIR / "wsi_features_titan.npz"
        if out_path.exists():
            print(f"\n[SKIP] {out_path.name} already exists.")
        else:
            print("\n" + "="*60)
            print("  Encoder: TITAN (CONCH v1.5 + slide encoder, 768-dim)")
            print("  Source : titan/extracted/titan/  (local weights, no network)")
            print("="*60)
            titan_model, conch_model, eval_transform = build_titan(device)
            case_ids, features = [], []
            for i, (pid, svs_path) in enumerate(to_process.items(), 1):
                print(f"[{i:3d}/{len(to_process)}] {pid}")
                feat = extract_slide_titan(svs_path, titan_model, conch_model,
                                           eval_transform, device)
                if feat is not None:
                    case_ids.append(pid)
                    features.append(feat)
            if features:
                _save(case_ids, features, "wsi_features_titan.npz")

    print("\nDone. Run phase4_h3_encoder_ablation.py next.")


if __name__ == "__main__":
    main()
