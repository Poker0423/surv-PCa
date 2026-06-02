#!/usr/bin/env python3
"""
Phase 2B: WSI Tile Extraction + ResNet50 Feature Extraction
============================================================
For each downloaded SVS file:
  1. Build a tissue mask from thumbnail via Otsu threshold
  2. Tile at the slide's 20x-equivalent magnification (256 × 256 px)
  3. Keep tiles whose tissue fraction ≥ 0.5
  4. Extract ResNet50-ImageNet features (2048-dim) in batches
  5. Mean-pool all tile features → one slide-level vector per patient

Output:
  experiments/features/wsi_features.npz
    case_ids : (N,)      TCGA patient IDs
    features : (N, 2048) float32 mean-pooled embeddings

Usage:
  conda run -n pca4 python experiments/phase2_wsi_preprocessing.py
  # requires: pip install openslide-python  (or brew install openslide)
"""

import json, sys, warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

warnings.filterwarnings("ignore")

ROOT         = Path(__file__).resolve().parents[1]
WSI_DIR      = Path("/Users/sh01840ml/Desktop/PCa/data/TCGA-PRAD/WSI")
FEATURES_DIR = ROOT / "experiments" / "features"
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

TILE_SIZE         = 256    # pixels at 20x
MAX_TILES         = 200    # random subsample if slide has more
TISSUE_THRESHOLD  = 0.5    # min tissue fraction to keep a tile
BATCH_SIZE        = 32


# ── ResNet50 feature extractor ────────────────────────────────────────────────
def build_extractor(device: torch.device) -> nn.Module:
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    # Strip final FC → output 2048-dim from AdaptiveAvgPool
    model = nn.Sequential(*list(model.children())[:-1])
    model.eval().to(device)
    return model


TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])


# ── Tissue detection ──────────────────────────────────────────────────────────
def build_tissue_mask(slide) -> tuple[np.ndarray, int]:
    """
    Returns (bool_mask, mask_level).
    mask is True where tissue is present, at the coarsest available level.
    """
    mask_level = slide.level_count - 1
    thumb = slide.read_region((0, 0), mask_level,
                               slide.level_dimensions[mask_level])
    gray  = np.array(thumb.convert("L"))

    _, binary = cv2.threshold(gray, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return binary.astype(bool), mask_level


# ── Find 20x magnification level ─────────────────────────────────────────────
def get_20x_level(slide) -> int:
    """Return the slide level closest to 20× (≈ 0.50 µm/px)."""
    try:
        mpp_x = float(slide.properties.get("openslide.mpp-x", 0) or 0)
    except (TypeError, ValueError):
        mpp_x = 0.0

    if mpp_x > 0:
        target_mpp = 0.50
        best_level, best_diff = 0, 1e9
        for lvl in range(slide.level_count):
            lvl_mpp = mpp_x * slide.level_downsamples[lvl]
            diff    = abs(lvl_mpp - target_mpp)
            if diff < best_diff:
                best_diff = diff
                best_level = lvl
        return best_level

    # Fallback: level 0 (may be 40×); use level 1 only if exactly 2× downsample
    if slide.level_count > 1 and abs(slide.level_downsamples[1] - 2.0) < 0.2:
        return 1
    return 0


# ── Enumerate tissue tiles ────────────────────────────────────────────────────
def get_tissue_tile_coords(slide, tissue_mask: np.ndarray,
                            mask_level: int, wsi_level: int) -> list[tuple[int, int]]:
    """
    Returns list of (x0_lv0, y0_lv0) — top-left corners in level-0 coordinates
    for tiles that pass the tissue fraction threshold.
    """
    W_wsi, H_wsi = slide.level_dimensions[wsi_level]
    ds_mask = slide.level_downsamples[mask_level]
    ds_wsi  = slide.level_downsamples[wsi_level]
    mh, mw  = tissue_mask.shape

    coords = []
    for y in range(0, H_wsi - TILE_SIZE + 1, TILE_SIZE):
        for x in range(0, W_wsi - TILE_SIZE + 1, TILE_SIZE):
            # Map WSI-level tile origin to level-0, then to mask coords
            x0 = int(x * ds_wsi)
            y0 = int(y * ds_wsi)

            mx_lo = min(int(x0 / ds_mask), mw - 1)
            my_lo = min(int(y0 / ds_mask), mh - 1)
            mx_hi = min(int((x0 + TILE_SIZE * ds_wsi) / ds_mask), mw)
            my_hi = min(int((y0 + TILE_SIZE * ds_wsi) / ds_mask), mh)

            region = tissue_mask[my_lo:my_hi, mx_lo:mx_hi]
            if region.size > 0 and region.mean() >= TISSUE_THRESHOLD:
                coords.append((x0, y0))

    return coords


# ── Feature extraction for one slide ─────────────────────────────────────────
def extract_slide_features(svs_path: Path,
                            extractor: nn.Module,
                            device: torch.device) -> np.ndarray | None:
    try:
        import openslide
    except ImportError:
        raise ImportError(
            "openslide-python is required.\n"
            "  macOS  : brew install openslide && pip install openslide-python\n"
            "  Linux  : sudo apt install openslide-tools && pip install openslide-python"
        )

    try:
        slide = openslide.OpenSlide(str(svs_path))
    except Exception as e:
        print(f"    [WARN] Cannot open {svs_path.name}: {e} — skipping")
        return None

    wsi_level                  = get_20x_level(slide)
    tissue_mask, mask_level    = build_tissue_mask(slide)
    coords                     = get_tissue_tile_coords(
        slide, tissue_mask, mask_level, wsi_level
    )

    if len(coords) == 0:
        print(f"    [WARN] No tissue tiles in {svs_path.name} — skipping")
        slide.close()
        return None

    # Random subsample
    rng = np.random.default_rng(42)
    if len(coords) > MAX_TILES:
        idx    = rng.choice(len(coords), MAX_TILES, replace=False)
        coords = [coords[i] for i in idx]

    W, H = slide.level_dimensions[wsi_level]
    print(
        f"    level={wsi_level}  slide=({W}×{H})  "
        f"tiles={len(coords)}  mask_level={mask_level}"
    )

    all_feats   = []
    batch_imgs  = []

    for i, (x0, y0) in enumerate(coords):
        tile = slide.read_region((x0, y0), wsi_level,
                                 (TILE_SIZE, TILE_SIZE)).convert("RGB")
        batch_imgs.append(TRANSFORM(tile))

        if len(batch_imgs) == BATCH_SIZE or i == len(coords) - 1:
            batch = torch.stack(batch_imgs).to(device)
            with torch.no_grad():
                feats = extractor(batch)           # (B, 2048, 1, 1)
                feats = feats.view(feats.size(0), -1).cpu().numpy()  # (B, 2048)
            all_feats.append(feats)
            batch_imgs = []

    slide.close()

    tile_features = np.concatenate(all_feats, axis=0)  # (N_tiles, 2048)
    return tile_features.mean(axis=0).astype(np.float32)  # (2048,)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Phase 2B: WSI Feature Extraction (ResNet50-ImageNet)")
    print("=" * 60)

    # Load selected patient list
    sample_path = FEATURES_DIR / "selected_patients.json"
    if sample_path.exists():
        with open(sample_path) as f:
            selected_patients = json.load(f)
        print(f"\nSelected patients: {len(selected_patients)}")
    else:
        print("\n[INFO] selected_patients.json not found — processing ALL SVS files")
        selected_patients = None

    # Find SVS files and map case_id → path (prefer DX1)
    svs_files = sorted(WSI_DIR.glob("*.svs"))
    print(f"SVS files found in WSI_DIR: {len(svs_files)}")

    patient_to_svs: dict[str, Path] = {}
    for svs in svs_files:
        # Case ID is the first three dash-delimited fields: TCGA-XX-XXXX
        parts    = svs.stem.split("-")
        case_id  = "-".join(parts[:3])
        is_dx1   = "DX1" in svs.name.upper()
        if case_id not in patient_to_svs or is_dx1:
            patient_to_svs[case_id] = svs

    if selected_patients is not None:
        to_process = {
            pid: patient_to_svs[pid]
            for pid in selected_patients
            if pid in patient_to_svs
        }
        missing = [pid for pid in selected_patients if pid not in patient_to_svs]
        if missing:
            print(
                f"[WARN] {len(missing)} selected patients have no SVS file yet:\n"
                f"       {missing[:8]}{'...' if len(missing) > 8 else ''}"
            )
    else:
        to_process = patient_to_svs

    print(f"Slides to process: {len(to_process)}\n")

    if len(to_process) == 0:
        print("ERROR: No slides to process. Run phase2_sampling.py first.")
        sys.exit(1)

    # Setup device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Compute device : {device}")

    print("Loading ResNet50 (ImageNet pretrained)...")
    extractor = build_extractor(device)
    print("Model ready.\n")

    # Extract features
    case_ids: list[str]      = []
    features_list: list[np.ndarray] = []

    for i, (pid, svs_path) in enumerate(to_process.items(), 1):
        print(f"[{i:3d}/{len(to_process)}] {pid}")
        print(f"    {svs_path.name}  ({svs_path.stat().st_size / 1e9:.2f} GB)")

        feat = extract_slide_features(svs_path, extractor, device)
        if feat is not None:
            case_ids.append(pid)
            features_list.append(feat)

    if len(features_list) == 0:
        print("\nERROR: No features extracted. Check openslide installation.")
        sys.exit(1)

    features_array = np.stack(features_list, axis=0)  # (N, 2048)
    print(f"\nExtracted features shape: {features_array.shape}")

    # Save
    out_path = FEATURES_DIR / "wsi_features.npz"
    np.savez(out_path,
             case_ids=np.array(case_ids, dtype=str),
             features=features_array)
    print(f"Saved → {out_path}")

    # Quick stats
    print(f"\n{'='*60}")
    print(f"  Slides processed  : {len(case_ids)}")
    print(f"  Feature dimension : {features_array.shape[1]}")
    print(f"  Feature mean ± std: {features_array.mean():.4f} ± {features_array.std():.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
