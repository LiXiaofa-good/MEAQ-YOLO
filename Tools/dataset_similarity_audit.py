from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

PARAMS: Dict[str, float] = {
    "img_size": 256,           # grayscale analysis size (pixels)
    "hash_size": 8,            # 8x8  -> 64-bit hashes
    "hash_threshold": 10,      # candidate recall: min Hamming distance <= 10/64
    "dup_threshold": 5,        # near-duplicate: min Hamming distance <= 5/64
    "highpass_sigma": 4.0,     # high-pass filter for HP-NCC
    "ssim_window": 11,         # Gaussian window (Wang et al. 2004)
    "ssim_sigma": 1.5,
    "ssim_border": 5,          # pixels excluded at each border
}

VERDICT_RANK = {"exact": 3, "near_duplicate": 2, "review": 1}


# ---------------------------------------------------------------------------
# Image loading and descriptors
# ---------------------------------------------------------------------------
def load_gray(path: str, size: int) -> np.ndarray:
    """Grayscale float32 image re-scaled to size x size (aspect not preserved)."""
    with Image.open(path) as im:
        if im.format == "JPEG" and im.mode in ("RGB", "L", "CMYK"):
            try:
                im.draft("RGB", (size * 2, size * 2))   # DCT-scaled fast decode
            except Exception:
                pass
        im = ImageOps.exif_transpose(im).convert("L")
        im = im.resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.float32)


def compute_hashes(g: np.ndarray, hash_size: int) -> np.ndarray:
    """Return (2, hash_size^2) uint8 bit codes: [pHash, dHash]."""
    h = int(hash_size)
    # pHash: 2D DCT on a (4h x 4h) image, lowest h x h coefficients vs median
    side = 4 * h
    d = cv2.dct(cv2.resize(g, (side, side), interpolation=cv2.INTER_AREA))
    low = d[:h, :h]
    ph = (low > float(np.median(low))).astype(np.uint8).reshape(-1)
    # dHash: horizontal gradient of an h x (h+1) thumbnail
    r = cv2.resize(g, (h + 1, h), interpolation=cv2.INTER_AREA)
    dh = (r[:, 1:] > r[:, :-1]).astype(np.uint8).reshape(-1)
    return np.stack([ph, dh])


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _feat_chunk(args):
    paths, size, hsize = args
    n = len(paths)
    m = hsize * hsize
    hashes = np.zeros((n, 2, m), dtype=np.uint8)
    md5s = []
    for i, p in enumerate(paths):
        hashes[i] = compute_hashes(load_gray(p, size), hsize)
        md5s.append(md5_file(p))
    return hashes, md5s


def build_features(split_dir: str, names: List[str], p: Dict[str, float],
                   cache_path: str, force: bool, jobs: int):
    sig = hashlib.sha256()
    sig.update(json.dumps(p, sort_keys=True).encode())
    sig.update(b"|".join(n.encode("utf-8") for n in names))
    sig = sig.hexdigest()[:32]
    if not force and os.path.isfile(cache_path):
        try:
            z = np.load(cache_path, allow_pickle=False)
            if str(z["signature"]) == sig and list(z["names"]) == names:
                return z["hashes"], list(z["md5s"])
        except Exception:
            pass
    paths = [os.path.join(split_dir, n) for n in names]
    chunks = [paths[i:i + 64] for i in range(0, len(paths), 64)]
    parts_h, parts_m = [], []
    if jobs > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for hs, ms in ex.map(_feat_chunk,
                                 [(c, int(p["img_size"]), int(p["hash_size"]))
                                  for c in chunks]):
                parts_h.append(hs)
                parts_m.extend(ms)
    else:
        for c in chunks:
            hs, ms = _feat_chunk((c, int(p["img_size"]), int(p["hash_size"])))
            parts_h.append(hs)
            parts_m.extend(ms)
    hashes = np.concatenate(parts_h, axis=0)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, names=np.array(names), hashes=hashes,
                        md5s=np.array(parts_m), signature=np.array(sig))
    return hashes, parts_m


# ---------------------------------------------------------------------------
# Pairwise Hamming distance candidates
# ---------------------------------------------------------------------------
def candidate_pairs(Hq: np.ndarray, Ht: np.ndarray, threshold: int,
                    same: bool) -> List[Tuple[int, int, int, int]]:
    """Return (i, j, dist_pHash, dist_dHash) for pairs with
    min(dist_pHash, dist_dHash) <= threshold.

    Hq (Nq, 2, 64) and Ht (Nt, 2, 64) carry bits in {0, 1}.  With same=True,
    Hq is Ht and only unordered pairs i < j (no self-matches) are returned.
    """
    bits = int(Hq.shape[2])
    Nq, Nt = Hq.shape[0], Ht.shape[0]
    # map {0,1} -> {-1,+1}:  dot = bits - 2*Hamming  =>  Hamming = (bits - dot)/2
    Tp = [Ht[:, c, :].astype(np.float32) * 2.0 - 1.0 for c in range(2)]
    out: List[Tuple[int, int, int, int]] = []
    chunk = 512
    for i0 in range(0, Nq, chunk):
        i1 = min(Nq, i0 + chunk)
        dmat = []
        for c in range(2):
            q = Hq[i0:i1, c, :].astype(np.float32) * 2.0 - 1.0
            d = np.rint(bits / 2.0 - 0.5 * (q @ Tp[c].T)).astype(np.int16)
            dmat.append(d)
        mask = np.minimum(dmat[0], dmat[1]) <= threshold
        if same:
            rows = np.arange(i0, i1)[:, None]
            cols = np.arange(Nt)[None, :]
            mask &= cols > rows
        if not mask.any():
            continue
        rr, cc = np.nonzero(mask)
        for r, c in zip(rr.tolist(), cc.tolist()):
            out.append((i0 + r, c, int(dmat[0][r, c]), int(dmat[1][r, c])))
    return out


# ---------------------------------------------------------------------------
# Auxiliary verification (alignment + SSIM + NCC + HP-NCC)
# ---------------------------------------------------------------------------
_GCACHE: Dict[str, np.ndarray] = {}
_HANN: Dict[int, np.ndarray] = {}
_VCFG: Dict[str, float] = {}


def _init_worker(cfg: Dict[str, float]) -> None:
    global _VCFG
    _VCFG = dict(cfg)


def _gray_cached(path: str) -> np.ndarray:
    g = _GCACHE.get(path)
    if g is None:
        if len(_GCACHE) > 400:
            _GCACHE.clear()
        g = load_gray(path, int(_VCFG["img_size"]))
        _GCACHE[path] = g
    return g


def _highpass(a: np.ndarray) -> np.ndarray:
    return a - cv2.GaussianBlur(a, (0, 0), float(_VCFG["highpass_sigma"]))


def _hann(size: int) -> np.ndarray:
    if size not in _HANN:
        _HANN[size] = cv2.createHanningWindow((size, size), cv2.CV_32F)
    return _HANN[size]


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM (Wang et al. 2004), Gaussian window, border excluded."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    k = (int(_VCFG["ssim_window"]), int(_VCFG["ssim_window"]))
    s = float(_VCFG["ssim_sigma"])
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    mu1 = cv2.GaussianBlur(a, k, s)
    mu2 = cv2.GaussianBlur(b, k, s)
    mu1s, mu2s, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sig1 = cv2.GaussianBlur(a * a, k, s) - mu1s
    sig2 = cv2.GaussianBlur(b * b, k, s) - mu2s
    sig12 = cv2.GaussianBlur(a * b, k, s) - mu12
    m = ((2.0 * mu12 + c1) * (2.0 * sig12 + c2)) / \
        ((mu1s + mu2s + c1) * (sig1 + sig2 + c2))
    br = int(_VCFG["ssim_border"])
    if br > 0:
        m = m[br:-br, br:-br]
    return float(m.mean())


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float64) - float(a.mean())
    y = b.astype(np.float64) - float(b.mean())
    den = float(math.sqrt(float((x * x).sum()) * float((y * y).sum())))
    return float((x * y).sum() / den) if den > 1e-9 else 0.0


def verify_pair(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Translation-align b onto a with phase correlation, then measure."""
    size = a.shape[0]
    ha, hb = _highpass(a), _highpass(b)
    try:
        (dx, dy), _ = cv2.phaseCorrelate(ha * _hann(size), hb * _hann(size))
    except Exception:
        dx = dy = 0.0
    if not (np.isfinite(dx) and np.isfinite(dy)) or abs(dx) > size or abs(dy) > size:
        dx = dy = 0.0
    best = None
    # the sign convention of phaseCorrelate differs between builds; try both
    for tx, ty in ((dx, dy), (-dx, -dy), (0.0, 0.0)):
        if abs(tx) < 0.05 and abs(ty) < 0.05:
            bw = b
        else:
            m = np.array([[1.0, 0.0, -tx], [0.0, 1.0, -ty]], dtype=np.float32)
            bw = cv2.warpAffine(b, m, (size, size), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        v = ncc(ha, _highpass(bw))
        if best is None or v > best[0]:
            best = (v, bw, tx, ty)
    hp_v, bw, tx, ty = best
    return {
        "shift_dx": round(float(tx), 2),
        "shift_dy": round(float(ty), 2),
        "ssim": round(ssim(a, bw), 4),
        "ncc": round(ncc(a, bw), 4),
        "hp_ncc": round(float(hp_v), 4),
    }


def _verify_task(task):
    key, pa, pb = task
    try:
        return key, verify_pair(_gray_cached(pa), _gray_cached(pb))
    except Exception as e:
        return key, {"error": f"{type(e).__name__}: {e}"}


def verdict_of(min_h: int, md5_equal: int, p: Dict[str, float]) -> str:
    if md5_equal:
        return "exact"
    if min_h <= p["dup_threshold"]:
        return "near_duplicate"
    return "review"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def list_images(d: str) -> List[str]:
    if not os.path.isdir(d):
        raise FileNotFoundError(f"image directory not found: {d}")
    return sorted(f for f in os.listdir(d)
                  if f.lower().endswith(IMG_EXTS) and os.path.isfile(os.path.join(d, f)))


def parse_scopes(spec: str, splits: Sequence[str]) -> List[str]:
    cross = [f"{splits[i]}-{splits[j]}"
             for i in range(len(splits)) for j in range(i + 1, len(splits))]
    within = [f"within:{s}" for s in splits]
    if spec.strip().lower() == "all":
        return within + cross
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok not in cross and tok not in within:
            raise ValueError(f"invalid scope '{tok}' (allowed: {within + cross})")
        out.append(tok)
    return out


class UnionFind:
    def __init__(self):
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def file_uri(p: str) -> str:
    return Path(os.path.abspath(p)).as_uri()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Duplicate / near-duplicate screening for YOLO datasets "
                    "(MD5 + pHash/dHash + aligned SSIM/NCC)")
    ap.add_argument("--root", default=".", help="dataset root containing images/<split>")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--scopes", default="all",
                    help="'all' or comma list from within:<split>, train-val, train-test, val-test")
    ap.add_argument("--out-dir", default="similarity_report")
    ap.add_argument("--jobs", type=int, default=0, help="worker processes (0 = auto)")
    ap.add_argument("--limit", type=int, default=0, help="debug: max images per split")
    ap.add_argument("--force-features", action="store_true")
    ap.add_argument("--gallery-max", type=int, default=200)
    ap.add_argument("--hash-threshold", type=int, default=None,
                    help=f"candidate threshold (default {PARAMS['hash_threshold']})")
    ap.add_argument("--dup-threshold", type=int, default=None,
                    help=f"near-duplicate threshold (default {PARAMS['dup_threshold']})")
    args = ap.parse_args(argv)

    p = dict(PARAMS)
    if args.hash_threshold is not None:
        p["hash_threshold"] = args.hash_threshold
    if args.dup_threshold is not None:
        p["dup_threshold"] = args.dup_threshold
    if p["dup_threshold"] > p["hash_threshold"]:
        print("[error] --dup-threshold must be <= --hash-threshold", file=sys.stderr)
        return 2

    jobs = args.jobs if args.jobs > 0 else max(1, min(8, (os.cpu_count() or 2) - 1))
    root = os.path.abspath(args.root)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    dirs = {s: os.path.join(root, "images", s) for s in splits}
    for s in splits:
        if not os.path.isdir(dirs[s]):
            print(f"[error] split '{s}' not found: {dirs[s]}", file=sys.stderr)
            return 2
    scopes = parse_scopes(args.scopes, splits)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(os.path.join(out_dir, "features"), exist_ok=True)

    t0 = time.time()
    names: Dict[str, List[str]] = {}
    hashes: Dict[str, np.ndarray] = {}
    md5s: Dict[str, List[str]] = {}
    print(f"[1/4] hashing and MD5 for {len(splits)} split(s), {jobs} worker(s)")
    for s in splits:
        ts = time.time()
        names[s] = list_images(dirs[s])
        if args.limit > 0:
            names[s] = names[s][:args.limit]
        h, m = build_features(dirs[s], names[s], p,
                              os.path.join(out_dir, "features", f"{s}.npz"),
                              args.force_features, jobs)
        hashes[s], md5s[s] = h, m
        print(f"      {s:<5} {len(names[s]):>6} images  ({time.time() - ts:5.1f}s)")

    # ------------------------------------------------------------- candidates
    print("[2/4] candidate recall (min Hamming over pHash, dHash)")
    cand_rows = []
    pair_totals: Dict[str, int] = {}
    for sc in scopes:
        ts = time.time()
        if sc.startswith("within:"):
            s = sc.split(":", 1)[1]
            raw = candidate_pairs(hashes[s], hashes[s], int(p["hash_threshold"]), same=True)
            pairs_iter = [((s, i), (s, j), a, b) for i, j, a, b in raw]
            pair_totals[sc] = len(names[s]) * (len(names[s]) - 1) // 2
        else:
            a, b = sc.split("-", 1)
            raw = candidate_pairs(hashes[a], hashes[b], int(p["hash_threshold"]), same=False)
            pairs_iter = [((a, i), (b, j), x, y) for i, j, x, y in raw]
            pair_totals[sc] = len(names[a]) * len(names[b])
        print(f"      {sc:<14} {pair_totals[sc]:>11,} pairs -> {len(pairs_iter):>5} candidates "
              f"({time.time() - ts:.1f}s)")
        for (sa, ia), (sb, ib), d0, d1 in pairs_iter:
            cand_rows.append({
                "scope": sc,
                "split_a": sa, "image_a": names[sa][ia],
                "split_b": sb, "image_b": names[sb][ib],
                "phash_hamming": d0, "dhash_hamming": d1, "min_hamming": min(d0, d1),
            })

    # ------------------------------------------------------------- verification
    print(f"[3/4] alignment + SSIM / NCC / HP-NCC for {len(cand_rows)} candidates")
    md5_by_name = {s: {n: m for n, m in zip(names[s], md5s[s])} for s in splits}
    tasks = []
    for k, r in enumerate(cand_rows):
        pa = os.path.join(dirs[r["split_a"]], r["image_a"])
        pb = os.path.join(dirs[r["split_b"]], r["image_b"])
        tasks.append(((k,), pa, pb))
    metrics: Dict[int, Dict] = {}
    errors = 0
    if tasks:
        chunks = max(1, min(64, len(tasks) // (jobs * 8) or 1))
        with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker,
                                 initargs=(p,)) as ex:
            for key, m in ex.map(_verify_task, tasks, chunksize=chunks):
                if "error" in m:
                    errors += 1
                    if errors <= 5:
                        print(f"      [warn] pair {key}: {m['error']}")
                    continue
                metrics[key[0]] = m
    for k, r in enumerate(cand_rows):
        m = metrics.get(k)
        if m is None:
            continue
        r.update(m)
        r["md5_equal"] = int(md5_by_name[r["split_a"]][r["image_a"]] ==
                             md5_by_name[r["split_b"]][r["image_b"]])
        r["verdict"] = verdict_of(r["min_hamming"], r["md5_equal"], p)

    rows = [r for r in cand_rows if "verdict" in r]
    rows.sort(key=lambda r: (-VERDICT_RANK[r["verdict"]], r["min_hamming"],
                             -r["hp_ncc"], r["scope"], r["image_a"], r["image_b"]))
    flagged = [r for r in rows if r["verdict"] in ("exact", "near_duplicate")]

    # -------------------------------------------------------------- clusters
    uf = UnionFind()
    for r in flagged:
        uf.union(f"{r['split_a']}/{r['image_a']}", f"{r['split_b']}/{r['image_b']}")
    comps: Dict[str, List[str]] = {}
    for node in list(uf.parent):
        comps.setdefault(uf.find(node), []).append(node)
    groups = sorted((sorted(v) for v in comps.values() if len(v) > 1),
                    key=lambda g: (-len(g), g[0]))

    # ------------------------------------------------------------------- write
    cols = ["scope", "split_a", "image_a", "split_b", "image_b",
            "phash_hamming", "dhash_hamming", "min_hamming",
            "shift_dx", "shift_dy", "ssim", "ncc", "hp_ncc", "md5_equal", "verdict"]

    def write_csv(path: str, data: List[Dict]) -> None:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(data)

    write_csv(os.path.join(out_dir, "candidate_pairs.csv"), rows)
    write_csv(os.path.join(out_dir, "flagged_pairs.csv"), flagged)

    with open(os.path.join(out_dir, "duplicate_groups.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "size", "members"])
        for gi, g in enumerate(groups, 1):
            w.writerow([gi, len(g), "; ".join(g)])

    per_scope: Dict[str, Dict[str, int]] = {}
    for sc in scopes:
        sub = [r for r in rows if r["scope"] == sc]
        per_scope[sc] = {
            "candidates": len(sub),
            "exact": sum(1 for r in sub if r["verdict"] == "exact"),
            "near_duplicate": sum(1 for r in sub if r["verdict"] == "near_duplicate"),
            "review": sum(1 for r in sub if r["verdict"] == "review"),
        }
    tot = {k: sum(per_scope[sc][k] for sc in scopes)
           for k in ("candidates", "exact", "near_duplicate", "review")}
    summary = {
        "tool": "dataset_similarity_audit.py",
        "method": "MD5 exact match + pHash/dHash Hamming recall + aligned SSIM/NCC/HP-NCC (auxiliary)",
        "parameters": p,
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "opencv": cv2.__version__, "pillow": Image.__version__},
        "dataset_root": root,
        "splits": {s: {"dir": dirs[s], "n_images": len(names[s])} for s in splits},
        "scopes": scopes,
        "compared_pairs": pair_totals,
        "per_scope": per_scope,
        "totals": tot,
        "duplicate_groups": len(groups),
        "redundant_images": sum(len(g) - 1 for g in groups),
        "verification_errors": errors,
        "runtime_seconds": round(time.time() - t0, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Markdown
    md = ["# Dataset image similarity audit", ""]
    md.append(f"- dataset root: `{root}`")
    md.append(f"- generated: {summary['timestamp']} ({summary['runtime_seconds']} s)")
    md.append(f"- environment: Python {summary['environment']['python']}, "
              f"numpy {np.__version__}, OpenCV {cv2.__version__}, Pillow {Image.__version__}")
    md.append("")
    md.append("## Method")
    md.append("")
    md.append("| step | descriptor | criterion |")
    md.append("|---|---|---|")
    md.append("| exact duplicate | MD5 of file bytes | identical |")
    md.append(f"| candidate recall | pHash + dHash (64-bit each) | min Hamming distance <= "
              f"{int(p['hash_threshold'])} / 64 |")
    md.append(f"| near-duplicate verdict | Hamming distance only | min Hamming distance <= "
              f"{int(p['dup_threshold'])} / 64 |")
    md.append(f"| auxiliary evidence | translation-aligned SSIM (Gaussian "
              f"{int(p['ssim_window'])}x{int(p['ssim_window'])}, sigma {p['ssim_sigma']}, "
              f"{int(p['ssim_border'])} px border excluded), NCC, HP-NCC (sigma "
              f"{p['highpass_sigma']}) | reported for every candidate, not used to gate the verdict |")
    md.append("")
    md.append("pHash and dHash bit conventions follow the `imagehash` package. "
              "aHash was evaluated and discarded (insufficient selectivity on this imagery).")
    md.append("")
    md.append("## Splits")
    md.append("")
    md.append("| split | images |")
    md.append("|---|---:|")
    for s in splits:
        md.append(f"| {s} | {len(names[s])} |")
    md.append("")
    md.append("## Results per scope")
    md.append("")
    md.append("| scope | compared pairs | candidates | exact | near_duplicate | review |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for sc in scopes:
        c = per_scope[sc]
        md.append(f"| {sc} | {pair_totals[sc]:,} | {c['candidates']} | {c['exact']} | "
                  f"{c['near_duplicate']} | {c['review']} |")
    md.append(f"| **total** | {sum(pair_totals.values()):,} | {tot['candidates']} | {tot['exact']} | "
              f"{tot['near_duplicate']} | {tot['review']} |")
    md.append("")
    md.append(f"Duplicate groups (exact / near_duplicate edges): {len(groups)} groups, "
              f"{summary['redundant_images']} redundant images.")
    md.append("")
    md.append("## Flagged pairs (exact / near_duplicate)")
    md.append("")
    if flagged:
        md.append("| verdict | scope | image A | image B | pHash | dHash | SSIM | NCC | HP-NCC | MD5 |")
        md.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in flagged:
            md.append(f"| {r['verdict']} | {r['scope']} | {r['image_a']} | {r['image_b']} | "
                      f"{r['phash_hamming']} | {r['dhash_hamming']} | {r['ssim']:.4f} | "
                      f"{r['ncc']:.4f} | {r['hp_ncc']:.4f} | {r['md5_equal']} |")
    else:
        md.append("None.")
    md.append("")
    md.append("## Review candidates (Hamming distance "
              f"{int(p['dup_threshold']) + 1}..{int(p['hash_threshold'])} / 64)")
    md.append("")
    review = [r for r in rows if r["verdict"] == "review"]
    if review:
        md.append("| scope | image A | image B | pHash | dHash | SSIM | NCC | HP-NCC |")
        md.append("|---|---|---|---:|---:|---:|---:|---:|")
        for r in review:
            md.append(f"| {r['scope']} | {r['image_a']} | {r['image_b']} | "
                      f"{r['phash_hamming']} | {r['dhash_hamming']} | {r['ssim']:.4f} | "
                      f"{r['ncc']:.4f} | {r['hp_ncc']:.4f} |")
    else:
        md.append("None.")
    md.append("")
    md.append("## Duplicate groups")
    md.append("")
    if groups:
        for gi, g in enumerate(groups, 1):
            md.append(f"{gi}. ({len(g)}) " + ", ".join(g))
    else:
        md.append("None.")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")

    # HTML gallery
    def gallery(items: List[Dict]) -> str:
        out = ["<!DOCTYPE html><html><head><meta charset='utf-8'>",
               "<title>Image similarity audit</title>",
               "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px;background:#f5f6f8}",
               ".pair{background:#fff;border:1px solid #d9dde3;border-radius:8px;padding:14px;"
               "margin:0 0 16px}.imgs{display:flex;gap:16px;flex-wrap:wrap}",
               ".imgs figure{margin:0;max-width:46%}.imgs img{max-width:100%;height:auto;"
               "border:1px solid #ccc}.meta{font-size:13px;color:#222;margin-top:8px}",
               ".tag{display:inline-block;padding:2px 8px;border-radius:10px;color:#fff;font-weight:600}",
               ".exact{background:#8e44ad}.near_duplicate{background:#c0392b}",
               ".review{background:#7f8c8d}</style></head><body>",
               f"<h1>Similarity audit: flagged pairs ({len(items)})</h1>"]
        for r in items:
            pa = os.path.join(dirs[r["split_a"]], r["image_a"])
            pb = os.path.join(dirs[r["split_b"]], r["image_b"])
            out.append(
                f"<div class='pair'><div class='imgs'>"
                f"<figure><img src='{file_uri(pa)}' loading='lazy'>"
                f"<figcaption>{html.escape(r['split_a'])} / {html.escape(r['image_a'])}</figcaption></figure>"
                f"<figure><img src='{file_uri(pb)}' loading='lazy'>"
                f"<figcaption>{html.escape(r['split_b'])} / {html.escape(r['image_b'])}</figcaption></figure>"
                f"</div><div class='meta'><span class='tag {r['verdict']}'>{r['verdict']}</span> "
                f"{html.escape(r['scope'])} &nbsp; pHash={r['phash_hamming']} "
                f"dHash={r['dhash_hamming']} &nbsp; SSIM={r['ssim']:.4f} "
                f"NCC={r['ncc']:.4f} HP-NCC={r['hp_ncc']:.4f} &nbsp; "
                f"md5_equal={r['md5_equal']}</div></div>")
        out.append("</body></html>")
        return "\n".join(out)

    with open(os.path.join(out_dir, "gallery.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(gallery(flagged[:max(0, args.gallery_max)]))

    print(f"[4/4] flagged: exact {tot['exact']}, near_duplicate {tot['near_duplicate']}, "
          f"review {tot['review']} (candidates {tot['candidates']}, errors {errors})")
    print(f"      report: {os.path.join(out_dir, 'summary.md')}")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
