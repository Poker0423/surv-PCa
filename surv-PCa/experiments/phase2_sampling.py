#!/usr/bin/env python3
"""
Phase 2A: Stratified Sampling + GDC WSI Download
=================================================
Strategy:
  - Sample 50 patients from 500 TCGA-PRAD using Gleason × event stratification
  - Force-include all 15 already-downloaded patients
  - Query GDC API (no token required, open-access) for selected patient WSI file IDs
  - Download new SVS files concurrently (skip already-present files)

Usage:
  conda run -n pca4 python experiments/phase2_sampling.py           # download
  conda run -n pca4 python experiments/phase2_sampling.py --dry-run # inspect plan

  --target-n  N       total cases to sample (default 50)
  --workers   W       concurrent download threads (default 3)
  --dry-run           query GDC and print plan without downloading
"""

import sys, json, os, time, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

ROOT         = Path(__file__).resolve().parents[1]
CLINICAL_TSV = Path("/Users/sh01840ml/Desktop/PCa/data/TCGA-PRAD/clinical/clinical_patient.tsv")
WSI_DIR      = Path("/Users/sh01840ml/Desktop/PCa/data/TCGA-PRAD/WSI")
FEATURES_DIR = ROOT / "experiments" / "features"
GDC_API      = "https://api.gdc.cancer.gov"

T_STAGE_MAP = {
    "T2a": 1, "T2b": 2, "T2c": 3,
    "T3a": 4, "T3b": 5, "T3c": 6, "T4": 7,
}


# ── Existing downloaded patients ──────────────────────────────────────────────
def get_existing_patients() -> set:
    manifest = WSI_DIR / "manifest.json"
    if not manifest.exists():
        return set()
    with open(manifest) as f:
        data = json.load(f)
    return {e["cases"][0]["submitter_id"] for e in data}


# ── Load + preprocess clinical data ──────────────────────────────────────────
def load_clinical() -> pd.DataFrame:
    df = pd.read_csv(CLINICAL_TSV, sep="\t", low_memory=False)

    df["time"]  = pd.to_numeric(df["DFS_MONTHS"], errors="coerce")
    df["event"] = (df["DFS_STATUS"] == "1:Recurred/Progressed").astype(int)
    df["event"] = np.where(df["time"] > 60, 0, df["event"])
    df["time"]  = df["time"].clip(upper=60)
    df = df.dropna(subset=["time", "PATIENT_ID"])

    df["gleason"] = pd.to_numeric(df["GLEASON_SCORE"], errors="coerce")
    df = df.dropna(subset=["gleason"])

    df["gleason_group"] = pd.cut(
        df["gleason"],
        bins=[0, 6, 7, 10],
        labels=["low", "intermediate", "high"],
        right=True,
    )
    return df


# ── Stratified sampling ───────────────────────────────────────────────────────
def stratified_sample(df: pd.DataFrame, existing: set,
                      target_n: int = 50, seed: int = 42) -> list[str]:
    rng = np.random.default_rng(seed)

    existing_in_clinical = (
        df[df["PATIENT_ID"].isin(existing)]["PATIENT_ID"].unique().tolist()
    )
    remaining = df[~df["PATIENT_ID"].isin(existing)].copy()

    need = target_n - len(existing_in_clinical)
    print(f"  Already downloaded : {len(existing_in_clinical)}")
    print(f"  Need from pool     : {need} (pool = {len(remaining)})")

    strata = remaining.groupby(["gleason_group", "event"], observed=True)
    total  = len(remaining)

    sampled = []
    for (g, e), group in strata:
        prop     = len(group) / total
        n_sample = max(1, round(prop * need))
        n_sample = min(n_sample, len(group))
        idx      = rng.choice(len(group), n_sample, replace=False)
        sampled.append(group.iloc[idx])

    sampled_df = pd.concat(sampled)

    # Trim or top-up to exactly `need`
    if len(sampled_df) > need:
        sampled_df = sampled_df.sample(need, random_state=seed)
    elif len(sampled_df) < need:
        gap = need - len(sampled_df)
        extra_pool = remaining[~remaining["PATIENT_ID"].isin(sampled_df["PATIENT_ID"])]
        extra = extra_pool.sample(min(gap, len(extra_pool)), random_state=seed)
        sampled_df = pd.concat([sampled_df, extra])

    all_patients = existing_in_clinical + sampled_df["PATIENT_ID"].tolist()
    all_patients = list(dict.fromkeys(all_patients))  # deduplicate, preserve order
    return all_patients


# ── GDC API: query files for specific patient IDs ─────────────────────────────
def query_gdc_for_patients(patient_ids: list[str]) -> list[dict]:
    payload = {
        "filters": {
            "op": "and",
            "content": [
                {"op": "in", "content": {
                    "field": "cases.submitter_id",
                    "value": patient_ids,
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
        "fields": "file_id,file_name,file_size,md5sum,cases.submitter_id,cases.case_id",
        "format": "JSON",
        "size": 500,
    }
    r = requests.post(f"{GDC_API}/files", json=payload, timeout=60)
    r.raise_for_status()
    hits = r.json()["data"]["hits"]
    print(f"  GDC returned {len(hits)} files for {len(patient_ids)} patients")
    return hits


def pick_one_per_patient(hits: list[dict]) -> dict[str, dict]:
    """Keep one file per patient, preferring DX1 over DX2+."""
    chosen: dict[str, dict] = {}
    for h in hits:
        pid  = h["cases"][0]["submitter_id"]
        name = h.get("file_name", "")
        if pid not in chosen or "DX1" in name.upper():
            chosen[pid] = h
    return chosen


# ── File downloader ───────────────────────────────────────────────────────────
def download_file(file_id: str, file_name: str,
                  expected_size: int, out_dir: Path,
                  retries: int = 3) -> tuple[str, str]:
    dest = out_dir / file_name
    if dest.exists() and dest.stat().st_size == expected_size:
        return file_name, "skipped"

    url = f"{GDC_API}/data/{file_id}"
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=600) as resp:
                resp.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in resp.iter_content(8 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            if dest.stat().st_size == expected_size:
                return file_name, "ok"
            return file_name, "size_mismatch"
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(10)
            else:
                return file_name, f"error: {e}"


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-n", type=int,  default=50)
    parser.add_argument("--workers",  type=int,  default=3)
    parser.add_argument("--dry-run",  action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("  Phase 2A: Stratified Sampling + GDC Download")
    print("=" * 60)

    # 1. Load clinical data
    print("\n[1] Loading clinical data...")
    df = load_clinical()
    print(f"    {len(df)} patients with valid survival data + Gleason score")

    existing = get_existing_patients()
    print(f"    {len(existing)} WSI already downloaded")

    # 2. Stratified sampling
    print(f"\n[2] Stratified sampling (target n={args.target_n})...")
    selected = stratified_sample(df, existing, target_n=args.target_n)
    print(f"    Total selected: {len(selected)}")

    # Print stratum breakdown
    df_sel = df[df["PATIENT_ID"].isin(selected)]
    print("\n    Stratum breakdown (Gleason × event):")
    breakdown = (
        df_sel
        .groupby(["gleason_group", "event"], observed=True)["PATIENT_ID"]
        .count()
        .rename("count")
    )
    for (g, e), cnt in breakdown.items():
        label = "recurred" if e == 1 else "censored"
        print(f"      Gleason {g:12s} {label:9s}: {cnt}")

    # Save selected patient list
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    sample_path = FEATURES_DIR / "selected_patients.json"
    with open(sample_path, "w") as f:
        json.dump(selected, f, indent=2)
    print(f"\n    Patient list saved → {sample_path}")

    # 3. Query GDC
    print("\n[3] Querying GDC API for WSI file metadata...")
    hits = query_gdc_for_patients(selected)

    patient_files = pick_one_per_patient(hits)
    new_files     = [v for pid, v in patient_files.items() if pid not in existing]
    print(f"    New files to download: {len(new_files)}")

    # Save combined manifest (existing + new)
    all_file_list = list(patient_files.values())
    manifest_path = WSI_DIR / "manifest_phase2.json"
    with open(manifest_path, "w") as f:
        json.dump(all_file_list, f, indent=2)
    print(f"    Phase-2 manifest saved → {manifest_path}")

    total_gb = sum(h.get("file_size", 0) for h in new_files) / 1024 ** 3
    print(f"    Estimated download: {total_gb:.1f} GB")

    # 4. Dry-run or actual download
    if args.dry_run or len(new_files) == 0:
        if len(new_files) == 0:
            print("\n  Nothing to download (all files already present).")
        else:
            print("\n[DRY-RUN] Files that would be downloaded:")
            for h in new_files:
                pid = h["cases"][0]["submitter_id"]
                gb  = h.get("file_size", 0) / 1024 ** 3
                print(f"  {pid:16s}  {gb:5.1f} GB  {h['file_name']}")
        return

    print(f"\n[4] Downloading {len(new_files)} files ({args.workers} workers)...")
    ok_count = skip_count = err_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as exe:
        futures = {
            exe.submit(
                download_file,
                h["file_id"],
                h["file_name"],
                h.get("file_size", 0),
                WSI_DIR,
            ): h["file_name"]
            for h in new_files
        }
        for i, fut in enumerate(as_completed(futures), 1):
            name, status = fut.result()
            if status == "ok":
                tag = "OK   "; ok_count += 1
            elif status == "skipped":
                tag = "SKIP "; skip_count += 1
            else:
                tag = "ERROR"; err_count += 1
            print(f"  [{i:3d}/{len(new_files)}] {tag} | {name}")

    print(f"\n{'='*60}")
    print(f"  Done  OK={ok_count}  SKIP={skip_count}  ERROR={err_count}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
