#!/usr/bin/env python3
"""
Phase 3: Full WSI Download for All TCGA-PRAD Patients
======================================================
Downloads H&E diagnostic slide images (SVS) for all TCGA-PRAD patients
that have DFS clinical data but no WSI yet.

Target: n ≥ 400 patients with clinical + WSI (current Phase-2: n = 35).

Strategy:
  1. Load all TCGA-PRAD patients with valid DFS_MONTHS (n ≈ 494)
  2. Find which already have SVS in WSI_DIR
  3. Query GDC API for the remaining patients
  4. Download in parallel (--workers N)

Output:
  /Users/sh01840ml/Desktop/PCa/data/TCGA-PRAD/WSI/*.svs
  experiments/features/all_patients.json   (full manifest)
  experiments/features/download_report.json

Usage:
  # Dry run: see what would be downloaded
  conda run -n pca4 python experiments/phase3_full_wsi_download.py --dry-run

  # Download up to 450 patients, 4 parallel workers
  conda run -n pca4 python experiments/phase3_full_wsi_download.py \
      --target-n 450 --workers 4

  # Resume interrupted download
  conda run -n pca4 python experiments/phase3_full_wsi_download.py --resume

Note:
  Total download size is ~400 × 0.5 GB ≈ 200 GB. Ensure sufficient disk space.
  GDC download tokens are NOT required (all files are "open access").
"""

import argparse, json, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

GDC_API      = "https://api.gdc.cancer.gov"
ROOT         = Path(__file__).resolve().parents[1]
CLINICAL_TSV = Path("/Users/sh01840ml/Desktop/PCa/data/TCGA-PRAD/clinical/clinical_patient.tsv")
WSI_DIR      = Path("/Users/sh01840ml/Desktop/PCa/data/TCGA-PRAD/WSI")
FEATURES_DIR = ROOT / "experiments" / "features"
WSI_DIR.mkdir(parents=True, exist_ok=True)
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

T_STAGE_MAP = {
    "T2a": 1, "T2b": 2, "T2c": 3,
    "T3a": 4, "T3b": 5, "T3c": 6, "T4": 7,
}


# ── Load full TCGA-PRAD clinical cohort ───────────────────────────────────────
def load_clinical_ids() -> list[str]:
    df = pd.read_csv(CLINICAL_TSV, sep="\t", low_memory=False)
    df["time"] = pd.to_numeric(df["DFS_MONTHS"], errors="coerce")
    df = df.dropna(subset=["time"])
    df["time"] = df["time"].clip(upper=60.0)
    ids = df["PATIENT_ID"].dropna().tolist()
    print(f"Clinical patients with DFS data: {len(ids)}")
    return ids


# ── Find already-downloaded SVS files ────────────────────────────────────────
def find_existing_svs(patient_ids: list[str]) -> dict[str, Path]:
    """Returns {case_id: svs_path} for patients that already have SVS."""
    pid2svs: dict[str, Path] = {}
    for svs in sorted(WSI_DIR.glob("*.svs")):
        parts   = svs.stem.split("-")
        case_id = "-".join(parts[:3])
        # Prefer DX1 slides
        if case_id not in pid2svs or "DX1" in svs.name.upper():
            pid2svs[case_id] = svs

    existing = {pid: pid2svs[pid] for pid in patient_ids if pid in pid2svs}
    missing  = [pid for pid in patient_ids if pid not in pid2svs]
    print(f"Already downloaded: {len(existing)} | Missing: {len(missing)}")
    return existing, missing


# ── GDC API helpers ───────────────────────────────────────────────────────────
def query_gdc_batch(patient_ids: list[str], batch_size: int = 200) -> list[dict]:
    """Query GDC for open-access Diagnostic Slide files in batches."""
    all_hits = []
    for i in range(0, len(patient_ids), batch_size):
        batch = patient_ids[i:i + batch_size]
        payload = {
            "filters": {
                "op": "and",
                "content": [
                    {"op": "in", "content": {
                        "field": "cases.submitter_id",
                        "value": batch,
                    }},
                    {"op": "in", "content": {
                        "field": "data_type",
                        "value": ["Slide Image"],
                    }},
                    {"op": "in", "content": {
                        "field": "experimental_strategy",
                        "value": ["Diagnostic Slide"],
                    }},
                    {"op": "in", "content": {
                        "field": "access",
                        "value": ["open"],
                    }},
                ],
            },
            "fields": "file_id,file_name,file_size,md5sum,cases.submitter_id",
            "format": "JSON",
            "size": batch_size * 3,
        }
        try:
            r = requests.post(f"{GDC_API}/files", json=payload, timeout=60)
            r.raise_for_status()
            hits = r.json()["data"]["hits"]
            all_hits.extend(hits)
            print(f"  Batch {i//batch_size + 1}: queried {len(batch)} patients"
                  f" → {len(hits)} files")
        except Exception as e:
            print(f"  [WARN] GDC query failed for batch {i//batch_size + 1}: {e}")
        time.sleep(0.5)

    return all_hits


def pick_one_per_patient(hits: list[dict]) -> dict[str, dict]:
    """Prefer DX1 over other slides; keep one per patient."""
    chosen: dict[str, dict] = {}
    for h in hits:
        if not h.get("cases"):
            continue
        pid  = h["cases"][0]["submitter_id"]
        name = h.get("file_name", "")
        if pid not in chosen or "DX1" in name.upper():
            chosen[pid] = h
    return chosen


# ── Download one file ─────────────────────────────────────────────────────────
def download_file(file_id: str, file_name: str,
                  expected_size: int, out_dir: Path,
                  retries: int = 3) -> tuple[str, str]:
    dest = out_dir / file_name
    if dest.exists():
        if dest.stat().st_size == expected_size:
            return file_name, "skipped"
        dest.unlink()  # partial file — re-download

    url = f"{GDC_API}/data/{file_id}"
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=900) as resp:
                resp.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in resp.iter_content(8 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            actual = dest.stat().st_size
            if actual == expected_size:
                return file_name, "ok"
            return file_name, f"size_mismatch ({actual} vs {expected_size})"
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(15)
            else:
                return file_name, f"error: {e}"


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-n", type=int, default=450,
                        help="Target number of patients with WSI (default: 450)")
    parser.add_argument("--workers", type=int, default=3,
                        help="Parallel download workers (default: 3)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Query GDC but do not download")
    parser.add_argument("--resume", action="store_true",
                        help="Skip already-downloaded files (default behaviour)")
    args = parser.parse_args()

    print("=" * 65)
    print("  Phase 3: Full WSI Download for TCGA-PRAD")
    print("=" * 65)

    # 1. Clinical cohort
    all_pids = load_clinical_ids()

    # 2. Already downloaded
    existing, missing = find_existing_svs(all_pids)
    already_n = len(existing)

    if already_n >= args.target_n:
        print(f"\n✓ Already have {already_n} slides — target ({args.target_n}) met.")
        print("  Run phase2_wsi_preprocessing.py --all to extract features.")
        return

    need = args.target_n - already_n
    download_candidates = missing[:need + 50]  # query a few extra for margin
    print(f"\nNeed to download ≈ {need} more slides "
          f"({already_n} already present).")

    # 3. Query GDC
    print("\n[GDC API] Querying available open-access SVS files...")
    hits = query_gdc_batch(download_candidates)
    chosen = pick_one_per_patient(hits)
    print(f"GDC: {len(chosen)} files available for {len(download_candidates)} patients")

    # Save manifest
    manifest_path = FEATURES_DIR / "all_patients.json"
    with open(manifest_path, "w") as f:
        json.dump({
            "all_clinical_patients": all_pids,
            "already_downloaded": list(existing.keys()),
            "gdc_available": list(chosen.keys()),
        }, f, indent=2)
    print(f"Manifest saved → {manifest_path}")

    if args.dry_run:
        total_gb = sum(h.get("file_size", 0) for h in chosen.values()) / 1e9
        print(f"\n[DRY RUN] Would download {len(chosen)} files "
              f"(~{total_gb:.1f} GB). Re-run without --dry-run to proceed.")
        return

    # 4. Download
    to_download = list(chosen.values())[:need + 20]
    total_gb = sum(h.get("file_size", 0) for h in to_download) / 1e9
    print(f"\n[DOWNLOAD] {len(to_download)} files (~{total_gb:.1f} GB) "
          f"with {args.workers} workers")
    print(f"Output dir: {WSI_DIR}\n")

    report: dict[str, str] = {}
    ok, skipped, failed = 0, 0, 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                download_file,
                h["file_id"], h["file_name"],
                h.get("file_size", 0), WSI_DIR,
            ): h["file_name"]
            for h in to_download
        }
        for fut in as_completed(futures):
            fname, status = fut.result()
            report[fname] = status
            if status == "ok":
                ok += 1
                print(f"  ✓ {fname}")
            elif status == "skipped":
                skipped += 1
            else:
                failed += 1
                print(f"  ✗ {fname}: {status}")
            print(f"    Progress: {ok+skipped}/{len(to_download)} "
                  f"(ok={ok}, skip={skipped}, fail={failed})", end="\r")

    print()
    report_path = FEATURES_DIR / "download_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*65}")
    print(f"  Downloaded: {ok}  |  Skipped: {skipped}  |  Failed: {failed}")
    print(f"  Report → {report_path}")
    total_with_wsi = already_n + ok + skipped
    print(f"  Total slides available: {total_with_wsi}")
    if total_with_wsi >= args.target_n:
        print(f"\n✓ Target {args.target_n} reached.")
        print("  Next: run phase2_wsi_preprocessing.py to extract features,")
        print("        then phase3_full_wsi_experiment.py for the full experiment.")
    else:
        print(f"\n  Still {args.target_n - total_with_wsi} short of target.")
        print("  Some patients may not have open-access diagnostic slides in GDC.")


if __name__ == "__main__":
    main()
