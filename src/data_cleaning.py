"""Data-quality checks: corrupted files, duplicates, train/valid leakage, odd formats."""
from __future__ import annotations

import hashlib
import io
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

try:
    from tqdm.auto import tqdm
except ImportError:  # progress bars are optional
    tqdm = None


def is_valid_image_bytes(data: bytes) -> tuple[bool, str]:
    """True if the bytes decode as a real image (used to reject bad user uploads)."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"[:120]


def inspect_file(path: Path) -> dict:
    rec = {"path": str(path), "cls": path.parent.name, "ok": True, "error": "",
           "md5": "", "width": 0, "height": 0, "mode": "", "bytes": 0}
    try:
        data = path.read_bytes()
        rec["bytes"] = len(data)
        rec["md5"] = hashlib.md5(data).hexdigest()
        with Image.open(io.BytesIO(data)) as im:
            im.load()  # full decode catches truncated files that verify() misses
            rec.update(width=im.width, height=im.height, mode=im.mode)
    except Exception as exc:
        rec["ok"], rec["error"] = False, f"{type(exc).__name__}: {exc}"[:120]
    return rec


def scan_images(directory, workers: int = 8) -> pd.DataFrame:
    """Scan every file under `directory` -> DataFrame (one row per file)."""
    files = [p for p in Path(directory).rglob("*") if p.is_file()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        it = pool.map(inspect_file, files)
        if tqdm is not None:
            it = tqdm(it, total=len(files), desc=f"scanning {Path(directory).name}")
        rows = list(it)
    return pd.DataFrame(rows)


def quarantine_files(paths, source_root, quarantine_dir) -> int:
    """Move (not delete) problem files into quarantine_dir, preserving class sub-folders."""
    moved = 0
    for p in paths:
        p = Path(p)
        dest = Path(quarantine_dir) / p.relative_to(source_root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(p), str(dest))
            moved += 1
        except OSError as exc:
            print(f"[warn] could not move {p.name}: {exc}")
    return moved


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def _images_only(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["path"].str.lower().str.endswith(IMAGE_EXTS)]


def find_problem_files(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> pd.DataFrame:
    """Decide which files to quarantine. Returns DataFrame[split, path, reason].

    corrupt           - image cannot be fully decoded
    label_conflict    - identical bytes stored under different class labels (ambiguous label)
    duplicate         - exact duplicate inside the same split (first copy is kept)
    train_valid_leak  - training image that also exists in the validation folder
    """
    rows = []
    t_all, v_all = _images_only(train_df), _images_only(valid_df)
    for split, df in (("train", t_all), ("valid", v_all)):
        rows += [(split, p, "corrupt") for p in df.loc[~df["ok"], "path"]]

    t, v = t_all[t_all["ok"]], v_all[v_all["ok"]]
    both = pd.concat([t.assign(split="train"), v.assign(split="valid")])
    if len(both):
        n_labels = both.groupby("md5")["cls"].nunique()
        conflict = set(n_labels[n_labels > 1].index)
        rows += [(r["split"], r["path"], "label_conflict") for _, r in both[both["md5"].isin(conflict)].iterrows()]

    done = {r[1] for r in rows}
    for split, df in (("train", t), ("valid", v)):
        dup = df[df.duplicated("md5", keep="first") & ~df["path"].isin(done)]
        rows += [(split, p, "duplicate") for p in dup["path"]]

    done = {r[1] for r in rows}
    leak = t[t["md5"].isin(set(v["md5"])) & ~t["path"].isin(done)]
    rows += [("train", p, "train_valid_leak") for p in leak["path"]]
    return pd.DataFrame(rows, columns=["split", "path", "reason"])


def apply_quarantine(report: pd.DataFrame, roots: dict, quarantine_dir) -> int:
    """Move every file listed in `report` to quarantine_dir/<split>/<reason>/<class>/<file>."""
    moved = 0
    for (split, reason), grp in report.groupby(["split", "reason"]):
        moved += quarantine_files(grp["path"], roots[split], Path(quarantine_dir) / split / reason)
    return moved


def sanitize_upload_dir(upload_dir, quarantine_dir) -> dict:
    """Clean user-uploaded retraining data (corrupt images + exact duplicates per class)."""
    upload_dir = Path(upload_dir)
    if not upload_dir.exists():
        return {"scanned": 0, "corrupt": 0, "duplicates": 0}
    df = _images_only(scan_images(upload_dir))
    df = df[df["path"].map(lambda p: Path(p).parent != upload_dir)]  # ignore stray files in the root
    corrupt = df.loc[~df["ok"], "path"].tolist()
    good = df[df["ok"]]
    dups = good[good.duplicated(["md5", "cls"], keep="first")]["path"].tolist()
    quarantine_files(corrupt + dups, upload_dir, Path(quarantine_dir) / "uploads")
    return {"scanned": int(len(df)), "corrupt": len(corrupt), "duplicates": len(dups)}
