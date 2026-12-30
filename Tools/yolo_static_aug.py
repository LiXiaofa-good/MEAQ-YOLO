from __future__ import annotations

import argparse
import copy
import io
import json
import os
import sys
import time
import traceback
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    print("Missing dependency opencv-python: pip install opencv-python", file=sys.stderr)
    raise

from PIL import Image

# --------------------------------------------------------------------------
# Default configuration: every entry is a "range"; the intervals were taken
# from statistics of existing augmented datasets
# --------------------------------------------------------------------------
DEFAULT_CONFIG: Dict = {
    "seed": 0,                              # random seed (--seed on the CLI takes precedence)
    "variants": ["orig", "aff", "col", "deg"],

    "aff": {
        "rotate_deg": [-15.0, 15.0],        # rotation range (degrees)
        "shear_deg": [-10.0, 10.0],         # shear range (degrees)
        "scale": [0.8, 1.2],                # x/y scale range (sampled independently)
        "translate_ratio": [-0.05, 0.05],   # translation of the image centre, as a fraction of side length
        "translate_round": True,            # round the translation to whole pixels
        "interpolation": "linear",          # linear / cubic / nearest
        "border": "constant_0",             # constant_0 / reflect / reflect_101 / replicate
        "min_visible": 0.1,                 # visible-area ratio threshold; box is dropped below it
    },

    "col": {
        "hue_shift": [-12, 12],             # hue shift (HSV full 0-255 scale, approx. +-17 degrees)
        "sat_gain": [0.85, 1.25],           # S_out = clip(gain*S + bias)
        "sat_bias": [-25.0, 33.0],
        "val_gain": [0.91, 1.06],           # V_out = clip(gain*V + bias)
        "val_bias": [-39.0, 46.0],
        "gamma": 1.0,                       # gamma applied to the V channel; 1.0 = disabled
        "keep_gray_axis": True,             # pixels with S==0 stay at S==0
    },

    "deg": {
        "p_motion_blur": 0.425,             # probability of the motion-blur branch; otherwise noise+JPEG
        "motion_blur": {
            "length": [2, 7],               # number of kernel taps (integer)
            "angle_deg": [0.0, 360.0],      # blur direction
            "border": "reflect_101",
        },
        "noise_jpeg": {
            "sigma": [1.0, 6.0],            # Gaussian noise std (0-255 scale)
            "quality": [30, 70],            # JPEG quality factor (integer)
            "mono": False,                  # True: one shared noise field for all three channels
        },
    },

    "label": {
        "newline": "\r\n",                  # line ending
        "float32": True,                    # write values at float32 precision
    },
}

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
PREFIXES = ("orig", "aff", "col", "deg")

_INTERP = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC, "nearest": cv2.INTER_NEAREST}
_BORDER = {
    "constant_0": (cv2.BORDER_CONSTANT, 0),
    "reflect": (cv2.BORDER_REFLECT, None),
    "reflect_101": (cv2.BORDER_REFLECT_101, None),
    "replicate": (cv2.BORDER_REPLICATE, None),
}


# --------------------------------------------------------------------------
# Shared utilities
# --------------------------------------------------------------------------
def log(msg: str, fh=None) -> None:
    line = time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


def deep_update(base: Dict, override: Dict) -> Dict:
    """Recursively merge override into base (override wins)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def make_rng(seed: int, name: str) -> np.random.Generator:
    """Derive an independent RNG stream per (seed, file name): results are order-independent and reproducible."""
    return np.random.default_rng([int(seed) & 0x7FFFFFFF, zlib.crc32(name.encode("utf-8"))])


def sample(rng: np.random.Generator, spec):
    """Sample one scalar according to a "range" spec.

    A number -> fixed value; [low, high] -> uniform sampling (integers if both
    ends are integers).
    """
    if isinstance(spec, (int, float)):
        return spec
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        lo, hi = spec
        if isinstance(lo, int) and isinstance(hi, int):
            return int(rng.integers(lo, hi + 1))
        return float(rng.uniform(float(lo), float(hi)))
    raise ValueError("Expected a number or a [low, high] range, got: %r" % (spec,))


# --------------------------------------------------------------------------
# Label I/O
# --------------------------------------------------------------------------
def read_labels(path: str) -> List[List[float]]:
    """Read a YOLO label file; return [[cls, cx, cy, w, h], ...]."""
    boxes: List[List[float]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            if len(parts) < 5:
                raise ValueError("%s line %d has fewer than 5 fields" % (path, ln))
            boxes.append([float(parts[0])] + [float(x) for x in parts[1:5]])
    return boxes


def write_labels(path: str, boxes: List[List[float]], cfg: Dict) -> None:
    """Write a YOLO label file."""
    nl = cfg.get("newline", "\r\n")
    use_f32 = bool(cfg.get("float32", True))
    lines = []
    for b in boxes:
        vals = []
        for v in b[1:5]:
            v = float(v)
            if use_f32:
                v = float(np.float32(v))
            vals.append(repr(v))
        lines.append("%d %s" % (int(round(float(b[0]))), " ".join(vals)))
    data = (nl.join(lines) + nl) if lines else ""
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(data)


# --------------------------------------------------------------------------
# (a) Original image: returned as-is, saved with PIL default settings
# --------------------------------------------------------------------------
def aug_orig(img: Image.Image):
    return img


# --------------------------------------------------------------------------
# (b) Rotation + affine transform
# --------------------------------------------------------------------------
def build_affine_matrix(W: int, H: int, rng: np.random.Generator, cfg: Dict) -> np.ndarray:
    """Build the 2x3 affine matrix.

    Linear part A = R(theta) . Shear(phi) . diag(sx, sy);
    the translation maps the image centre (W/2, H/2) to (W/2 + ox, H/2 + oy).
    """
    theta = np.radians(sample(rng, cfg["rotate_deg"]))
    phi = np.radians(sample(rng, cfg["shear_deg"]))
    sx = sample(rng, cfg["scale"])
    sy = sample(rng, cfg["scale"])
    tr = cfg["translate_ratio"]
    ox = sample(rng, tr) * W
    oy = sample(rng, tr) * H
    if cfg.get("translate_round", True):
        ox, oy = float(round(ox)), float(round(oy))

    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    Sh = np.array([[1.0, np.tan(phi)], [0.0, 1.0]])
    S = np.array([[sx, 0.0], [0.0, sy]])
    A = R @ Sh @ S

    center = np.array([W / 2.0, H / 2.0])
    t = (center + np.array([ox, oy])) - A @ center
    return np.hstack([A, t.reshape(2, 1)])


def aug_affine(arr: np.ndarray, rng: np.random.Generator, cfg: Dict) -> Tuple[np.ndarray, np.ndarray]:
    H, W = arr.shape[:2]
    M = build_affine_matrix(W, H, rng, cfg)
    bmode, bval = _BORDER.get(cfg.get("border", "constant_0"), (cv2.BORDER_CONSTANT, 0))
    kwargs = dict(flags=_INTERP.get(cfg.get("interpolation", "linear"), cv2.INTER_LINEAR), borderMode=bmode)
    if bval is not None:
        kwargs["borderValue"] = bval
    out = cv2.warpAffine(arr, M.astype(np.float64), (W, H), **kwargs)
    return out, M


def transform_boxes(boxes: List[List[float]], M: np.ndarray, W: int, H: int,
                    min_visible: float = 0.1) -> List[List[float]]:
    """Geometric label transform: corners -> axis-aligned box -> clip -> visible-area filter."""
    A, t = M[:, :2], M[:, 2]
    out: List[List[float]] = []
    for b in boxes:
        cls, cx, cy, bw, bh = b[0], b[1], b[2], b[3], b[4]
        x1, x2 = (cx - bw / 2.0) * W, (cx + bw / 2.0) * W
        y1, y2 = (cy - bh / 2.0) * H, (cy + bh / 2.0) * H
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
        tp = pts @ A.T + t
        nx1, ny1 = tp[:, 0].min(), tp[:, 1].min()
        nx2, ny2 = tp[:, 0].max(), tp[:, 1].max()
        area_full = max(nx2 - nx1, 0.0) * max(ny2 - ny1, 0.0)
        if area_full <= 0:
            continue
        cx1, cx2 = np.clip(nx1, 0, W), np.clip(nx2, 0, W)
        cy1, cy2 = np.clip(ny1, 0, H), np.clip(ny2, 0, H)
        vis = max(cx2 - cx1, 0.0) * max(cy2 - cy1, 0.0)
        if vis / area_full < min_visible:
            continue
        out.append([cls,
                    (cx1 + cx2) / 2.0 / W, (cy1 + cy2) / 2.0 / H,
                    (cx2 - cx1) / W, (cy2 - cy1) / H])
    return out


# --------------------------------------------------------------------------
# (c) Colour and contrast jitter
# --------------------------------------------------------------------------
def aug_color(arr: np.ndarray, rng: np.random.Generator, cfg: Dict) -> np.ndarray:
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV_FULL).astype(np.float64)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    dH = float(sample(rng, cfg["hue_shift"]))
    aS = float(sample(rng, cfg["sat_gain"]))
    bS = float(sample(rng, cfg["sat_bias"]))
    aV = float(sample(rng, cfg["val_gain"]))
    bV = float(sample(rng, cfg["val_bias"]))
    gamma = float(sample(rng, cfg.get("gamma", 1.0)))

    if abs(gamma - 1.0) > 1e-6:
        V = 255.0 * np.power(np.clip(V, 0, 255) / 255.0, gamma)

    S2 = np.clip(aS * S + bS, 0, 255)
    if cfg.get("keep_gray_axis", True):
        S2 = np.where(S <= 0, 0.0, S2)      # keep the gray axis: S==0 -> S==0
    V2 = np.clip(aV * V + bV, 0, 255)
    H2 = np.mod(H + dH, 256.0)

    out_hsv = np.clip(np.round(np.stack([H2, S2, V2], axis=-1)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_hsv, cv2.COLOR_HSV2RGB_FULL)


# --------------------------------------------------------------------------
# (d) Noise and degradation
# --------------------------------------------------------------------------
def motion_blur_kernel(rng: np.random.Generator, cfg: Dict) -> np.ndarray:
    """Line-shaped motion-blur kernel: tap count sampled from length, direction from angle_deg."""
    L = int(sample(rng, cfg["length"]))
    L = max(L, 2)
    th = np.radians(sample(rng, cfg["angle_deg"]))
    seg = float(L) - 1.0                     # segment length = tap count - 1
    t = np.linspace(0.0, 1.0, 400)
    xs = np.round(t * seg * np.cos(th)).astype(np.int64)
    ys = np.round(t * seg * np.sin(th)).astype(np.int64)
    taps = sorted(set(zip(ys.tolist(), xs.tolist())))
    if len(taps) < 2:                        # fallback for extreme angles: horizontal line
        taps = [(0, i) for i in range(L)]
    r = int(max(max(abs(y) for y, _ in taps), max(abs(x) for _, x in taps)))
    k = np.zeros((2 * r + 1, 2 * r + 1), dtype=np.float32)
    for y, x in taps:
        k[y + r, x + r] = 1.0
    k /= k.sum()
    return k


def jpeg_roundtrip(arr: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def aug_degrade(arr: np.ndarray, rng: np.random.Generator, cfg: Dict) -> Tuple[np.ndarray, str]:
    """Noise and degradation: motion blur, or Gaussian noise + JPEG compression (one of the two)."""
    if float(rng.random()) < float(cfg.get("p_motion_blur", 0.425)):
        mb = cfg.get("motion_blur", {})
        k = motion_blur_kernel(rng, mb)
        bmode, _ = _BORDER.get(mb.get("border", "reflect_101"), (cv2.BORDER_REFLECT_101, None))
        return cv2.filter2D(arr, -1, k, borderType=bmode), "motion_blur"

    nj = cfg.get("noise_jpeg", {})
    sigma = float(sample(rng, nj["sigma"]))
    q = int(sample(rng, nj["quality"]))
    if nj.get("mono", False):
        nz = np.repeat(rng.normal(0.0, sigma, arr.shape[:2] + (1,)), 3, axis=2)
    else:
        nz = rng.normal(0.0, sigma, arr.shape)
    noisy = np.clip(arr.astype(np.float64) + nz, 0, 255).astype(np.uint8)
    return jpeg_roundtrip(noisy, q), "noise_jpeg"


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def save_image(img: Image.Image, dst, ext: str) -> None:
    """Save in the source image format; JPEG uses PIL default settings (quality=75), PNG is lossless."""
    fmt = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "bmp": "BMP",
           "webp": "WEBP", "tif": "TIFF", "tiff": "TIFF"}.get(ext.lower())
    if fmt is None:
        img.save(dst)
    else:
        img.save(dst, fmt)


def process_one(src_img: str, src_lab: Optional[str], out_img_dir: str, out_lab_dir: str,
                cfg: Dict, variants: List[str], logfh=None) -> Dict:
    """Process one source image and return a stats record (including log messages to emit)."""
    name = os.path.basename(src_img)
    stem, ext = os.path.splitext(name)
    ext = ext.lower()
    info = {"name": name, "variants": {}, "boxes_in": 0, "skipped": [], "messages": []}

    def note(msg: str) -> None:
        info["messages"].append(msg)
        if logfh is not None:
            log(msg, logfh)

    img = Image.open(src_img)
    img.load()
    if img.mode != "RGB":
        note("  [warn] %s is in %s mode; converted to RGB" % (name, img.mode))
        img_rgb = img.convert("RGB")
    else:
        img_rgb = img
    arr = np.asarray(img_rgb)
    H, W = arr.shape[:2]

    boxes = None
    if src_lab and os.path.isfile(src_lab):
        boxes = read_labels(src_lab)
        info["boxes_in"] = len(boxes)

    for v in variants:
        rng = make_rng(cfg.get("seed", 0), "%s|%s" % (v, name))
        dst_img = os.path.join(out_img_dir, "%s_%s%s" % (v, stem, ext))
        dst_lab = os.path.join(out_lab_dir, "%s_%s.txt" % (v, stem))
        try:
            if v == "orig":
                out_img, out_boxes = aug_orig(img), boxes
            elif v == "aff":
                out_arr, M = aug_affine(arr, rng, cfg["aff"])
                out_img = Image.fromarray(out_arr)
                out_boxes = transform_boxes(boxes, M, W, H,
                                            float(cfg["aff"].get("min_visible", 0.1))) \
                    if boxes is not None else None
            elif v == "col":
                out_img = Image.fromarray(aug_color(arr, rng, cfg["col"]))
                out_boxes = boxes
            elif v == "deg":
                out_arr, kind = aug_degrade(arr, rng, cfg["deg"])
                out_img = Image.fromarray(out_arr)
                out_boxes = boxes
                info["variants"][v] = {"kind": kind}
            else:
                raise ValueError("Unknown augmentation variant: %s" % v)

            save_image(out_img, dst_img, ext)
            if boxes is not None:
                write_labels(dst_lab, out_boxes, cfg.get("label", {}))
            info["variants"].setdefault(v, {})["boxes_out"] = 0 if out_boxes is None else len(out_boxes)
        except Exception as e:  # a failing variant does not abort the remaining variants
            info["skipped"].append(v)
            note("  [error] %s (%s): %s" % (name, v, e))
            note(traceback.format_exc())
    return info


def _worker(task):
    """Multiprocessing entry point (arguments must be picklable)."""
    try:
        return process_one(*task)
    except Exception as e:  # unreadable files are skipped and recorded
        name = os.path.basename(task[0])
        return {"name": name, "variants": {}, "boxes_in": 0, "skipped": [],
                "messages": ["[error] skipping file %s: %s" % (name, e), traceback.format_exc()],
                "failed": True}


def validate_outputs(src_images: List[str], out_img_dir: str, out_lab_dir: str,
                     variants: List[str], logfh) -> Dict:
    """Output verification: counts / naming / sample correspondence / label format."""
    rep = {"errors": [], "warnings": []}
    src_stems = {os.path.splitext(os.path.basename(p))[0]: p for p in src_images}

    # 1) Counts and naming
    expected = set()
    for v in variants:
        for stem, p in src_stems.items():
            expected.add("%s_%s%s" % (v, stem, os.path.splitext(os.path.basename(p))[1].lower()))
    actual = set(f for f in os.listdir(out_img_dir) if f.lower().endswith(IMG_EXTS))
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    rep["expected_images"] = len(expected)
    rep["actual_images"] = len(actual)
    rep["missing_images"] = missing[:50]
    rep["unexpected_images"] = extra[:50]
    if missing:
        rep["errors"].append("missing %d output image(s) (e.g. %s)" % (len(missing), missing[:3]))
    if extra:
        rep["warnings"].append("%d unexpected image(s) present" % len(extra))

    # 2) Sample correspondence: sizes match the source image
    bad_size = []
    for stem in list(src_stems)[:200]:
        src = src_stems[stem]
        ext = os.path.splitext(src)[1].lower()
        with Image.open(src) as im:
            sw, sh = im.size
        for v in variants:
            p = os.path.join(out_img_dir, "%s_%s%s" % (v, stem, ext))
            if not os.path.isfile(p):
                continue
            with Image.open(p) as im:
                if im.size != (sw, sh):
                    bad_size.append(os.path.basename(p))
    rep["size_mismatch"] = bad_size[:20]
    if bad_size:
        rep["errors"].append("size differs from source image: %s" % bad_size[:3])

    # 3) Label format
    bad_label, n_label, n_empty = [], 0, 0
    for v in variants:
        for stem in src_stems:
            p = os.path.join(out_lab_dir, "%s_%s.txt" % (v, stem))
            if not os.path.isfile(p):
                continue
            n_label += 1
            try:
                with open(p, "r", encoding="utf-8") as f:
                    txt = f.read()
                if not txt.strip():
                    n_empty += 1
                    continue
                for line in txt.splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    parts = s.split()
                    if len(parts) != 5:
                        raise ValueError("field count %d" % len(parts))
                    int(parts[0])
                    vals = [float(x) for x in parts[1:]]
                    if not all(0.0 <= x <= 1.0 for x in vals):
                        raise ValueError("coordinate out of range %s" % vals)
                    if vals[2] <= 0 or vals[3] <= 0:
                        raise ValueError("non-positive width/height %s" % vals)
            except Exception as e:
                bad_label.append("%s (%s)" % (os.path.basename(p), e))
    rep["label_files"] = n_label
    rep["empty_label_files"] = n_empty
    rep["bad_label_files"] = bad_label[:20]
    if bad_label:
        rep["errors"].append("malformed label files: %d (e.g. %s)" % (len(bad_label), bad_label[:3]))

    for e in rep["errors"]:
        log("[check][ERROR] " + e, logfh)
    for w in rep["warnings"]:
        log("[check][WARN] " + w, logfh)
    if not rep["errors"]:
        log("[check] all checks passed: images %d/%d, label files %d (%d empty)"
            % (rep["actual_images"], rep["expected_images"], n_label, n_empty), logfh)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Static augmentation for a YOLO training split (orig_/aff_/col_/deg_)")
    ap.add_argument("--images-dir", help="Input training image directory (images/train)")
    ap.add_argument("--labels-dir",
                    help="Input label directory; defaults to ../labels/<split> inferred from --images-dir")
    ap.add_argument("--out-dir", help="Output root (creates images/<split> and labels/<split>)")
    ap.add_argument("--out-images-dir", help="Explicit output image directory (overrides --out-dir)")
    ap.add_argument("--out-labels-dir", help="Explicit output label directory (overrides --out-dir)")
    ap.add_argument("--seed", type=int, default=None, help="Random seed (defaults to the value in the config)")
    ap.add_argument("--config", help="Parameter JSON file (merged recursively into the default config)")
    ap.add_argument("--dump-config", help="Write the default config template to this path and exit")
    ap.add_argument("--variants", help="Comma-separated list of variants; default orig,aff,col,deg")
    ap.add_argument("--limit", type=int, default=0, help="Process only the first N images (debugging)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="Number of worker processes (default 1; results do not depend on --jobs)")
    ap.add_argument("--skip-existing", action="store_true", help="Skip images whose outputs already exist")
    ap.add_argument("--dry-run", action="store_true", help="Run checks only, write no files")
    ap.add_argument("--log", help="Log file path (default <output root>/augment_log.txt)")
    ap.add_argument("--report", help="Report JSON path (default <output root>/augment_report.json)")
    args = ap.parse_args(argv)

    if args.dump_config:
        with open(args.dump_config, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, ensure_ascii=False, indent=2)
        print("Default config template written to ->", args.dump_config)
        return 0

    if not args.images_dir:
        ap.error("--images-dir is required")
    if not (args.out_dir or args.out_images_dir):
        ap.error("Either --out-dir or --out-images-dir is required")

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = deep_update(cfg, json.load(f))
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    variants = [v.strip() for v in args.variants.split(",")] if args.variants else list(cfg["variants"])
    for v in variants:
        if v not in PREFIXES:
            ap.error("Unknown variant %s (choose from %s)" % (v, ",".join(PREFIXES)))

    images_dir = os.path.abspath(args.images_dir)
    split = os.path.basename(images_dir)
    labels_dir = os.path.abspath(args.labels_dir) if args.labels_dir else \
        os.path.join(os.path.dirname(os.path.dirname(images_dir)), "labels", split)
    if not os.path.isdir(images_dir):
        ap.error("Image directory does not exist: %s" % images_dir)

    if args.out_images_dir:
        out_img_dir = os.path.abspath(args.out_images_dir)
        out_lab_dir = os.path.abspath(args.out_labels_dir) if args.out_labels_dir else \
            os.path.join(os.path.dirname(os.path.dirname(out_img_dir)), "labels", os.path.basename(out_img_dir))
        out_root = os.path.dirname(os.path.dirname(out_img_dir)) or out_img_dir
    else:
        out_root = os.path.abspath(args.out_dir)
        out_img_dir = os.path.join(out_root, "images", split)
        out_lab_dir = os.path.abspath(args.out_labels_dir) if args.out_labels_dir else \
            os.path.join(out_root, "labels", split)

    log_path = args.log or os.path.join(out_root, "augment_log.txt")
    report_path = args.report or os.path.join(out_root, "augment_report.json")

    src_images = sorted(os.path.join(images_dir, f) for f in os.listdir(images_dir)
                        if f.lower().endswith(IMG_EXTS))
    if args.limit and args.limit > 0:
        src_images = src_images[:args.limit]

    logfh = None
    if not args.dry_run:
        os.makedirs(out_img_dir, exist_ok=True)
        os.makedirs(out_lab_dir, exist_ok=True)
        os.makedirs(out_root, exist_ok=True)
        logfh = open(log_path, "a", encoding="utf-8")

    log("=" * 72, logfh)
    log("Input image dir  : %s" % images_dir, logfh)
    log("Input label dir  : %s%s" % (labels_dir, "" if os.path.isdir(labels_dir)
                                     else "  (does not exist, no labels will be written)"), logfh)
    log("Output image dir : %s" % out_img_dir, logfh)
    log("Output label dir : %s" % out_lab_dir, logfh)
    log("Variants         : %s" % ",".join(variants), logfh)
    log("Random seed      : %s" % cfg.get("seed", 0), logfh)
    log("Images to process: %d" % len(src_images), logfh)
    log("=" * 72, logfh)

    stats = {"processed": 0, "failed": 0, "skipped_variants": 0, "boxes_in": 0, "boxes_out": 0,
             "deg_kind": {}, "failed_files": []}

    def merge(info: Dict) -> None:
        for m in info.get("messages", []):
            log(m, logfh)
        if info.get("failed"):
            stats["failed"] += 1
            stats["failed_files"].append(info["name"])
            return
        stats["processed"] += 1
        stats["boxes_in"] += info["boxes_in"]
        for v, d in info["variants"].items():
            stats["boxes_out"] += d.get("boxes_out", 0)
            if v == "deg" and "kind" in d:
                stats["deg_kind"][d["kind"]] = stats["deg_kind"].get(d["kind"], 0) + 1
        stats["skipped_variants"] += len(info["skipped"])

    todo = []
    for src in src_images:
        name = os.path.basename(src)
        stem = os.path.splitext(name)[0]
        if args.skip_existing and all(
                os.path.exists(os.path.join(out_img_dir, "%s_%s%s" % (v, stem, os.path.splitext(name)[1])))
                for v in variants):
            continue
        todo.append((src, os.path.join(labels_dir, stem + ".txt"), out_img_dir, out_lab_dir, cfg, variants))

    t0 = time.time()
    jobs = max(1, int(args.jobs or 1))
    if jobs > 1 and len(todo) > 1:
        from concurrent.futures import ProcessPoolExecutor
        log("Worker processes : %d" % jobs, logfh)
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for i, info in enumerate(ex.map(_worker, todo, chunksize=4), 1):
                merge(info)
                if i % 200 == 0 or i == len(todo):
                    log("Progress %d/%d  elapsed %.1fs" % (i, len(todo), time.time() - t0), logfh)
    else:
        for i, task in enumerate(todo, 1):
            merge(_worker(task))
            if i % 200 == 0 or i == len(todo):
                log("Progress %d/%d  elapsed %.1fs" % (i, len(todo), time.time() - t0), logfh)

    log("-" * 72, logfh)
    log("Done: %d succeeded, %d failed, %d variant failures"
        % (stats["processed"], stats["failed"], stats["skipped_variants"]), logfh)
    log("Boxes: input %d -> output %d" % (stats["boxes_in"], stats["boxes_out"]), logfh)
    if stats["deg_kind"]:
        log("deg_ branch counts: %s" % json.dumps(stats["deg_kind"], ensure_ascii=False), logfh)

    if not args.dry_run:
        log("Running output checks ...", logfh)
        check = validate_outputs(src_images, out_img_dir, out_lab_dir, variants, logfh)
        report = {"config": cfg,
                  "input": {"images_dir": images_dir, "labels_dir": labels_dir, "n_images": len(src_images)},
                  "output": {"images_dir": out_img_dir, "labels_dir": out_lab_dir},
                  "stats": stats, "check": check}
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        log("Report written to: %s" % report_path, logfh)
        if logfh:
            logfh.close()
        return 1 if (check["errors"] or stats["failed"]) else 0
    if logfh:
        logfh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
