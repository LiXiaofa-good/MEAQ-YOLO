from __future__ import annotations

import csv
import gc
import math
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml


# =============================================================================
# 0. Project codebase path
# =============================================================================

# Must point to the Ultralytics codebase that contains the custom modules
# (RepDown, eshuffle-unirep, SRDHead, ...), not the pip-installed official one.
PROJECT_ROOT = Path("/hy-tmp/MEAQ-YOLO").resolve()

if not PROJECT_ROOT.exists():
    raise FileNotFoundError(f"Project directory not found: {PROJECT_ROOT}")

sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO  # noqa: E402
import ultralytics  # noqa: E402


# =============================================================================
# 1. Configuration (paper experiment parameters - edit here only)
# =============================================================================

# ---- 1.1 Weights under test (evaluated in definition order) -----------------

WEIGHTS: dict[str, str] = {

   }

# ---- 1.2 Dataset and measurement parameters ---------------------------------

DATA_YAML = Path(" ").resolve()

# Prefer the test split; fall back to val automatically when test is absent.
PREFERRED_SPLIT = "test"

DEVICE = 0
IMGSZ = 640

# Single-frame paper benchmarking always uses batch=1.
BATCH_SIZE = 1

# False: FP32; True: FP16. FP32 is used by default.
HALF = False

# TF32 is disabled for FP32 runs so the numerical protocol stays unambiguous.
ALLOW_TF32 = False

# Warm-up iterations per model (real images, excluded from the results).
WARMUP_RUNS = 30

# Number of times the whole test/val split is repeated; metrics are computed
# from the accumulated time over all images.
MEASURE_REPEATS = 3

# Post-processing parameters (identical for all models).
CONF = 0.25
IOU = 0.70
MAX_DET = 300

# ---- 1.3 Output --------------------------------------------------------------

OUTPUT_DIR = Path("paper_fps_benchmark")
OUTPUT_CSV = OUTPUT_DIR / "paper_fps_results.csv"
SOURCE_LIST = OUTPUT_DIR / "benchmark_sources.txt"

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# =============================================================================
# 2. Dataset path resolution
# =============================================================================

def resolve_path(value: str | Path, base: Path) -> Path:
    """Resolve a path from data.yaml (possibly relative) to an absolute path."""
    text = os.path.expandvars(os.path.expanduser(str(value)))
    path = Path(text)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def collect_images_from_txt(txt_path: Path, dataset_root: Path) -> list[Path]:
    """Read and validate images listed in a txt manifest; return absolute paths."""
    image_paths: list[Path] = []

    with txt_path.open("r", encoding="utf-8-sig") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            line_path = Path(os.path.expandvars(os.path.expanduser(line)))

            if line_path.is_absolute():
                candidates = [line_path.resolve()]
            else:
                candidates = [
                    (dataset_root / line_path).resolve(),
                    (txt_path.parent / line_path).resolve(),
                ]

            selected_path = None
            for candidate in candidates:
                if (
                    candidate.is_file()
                    and candidate.suffix.lower() in IMAGE_SUFFIXES
                ):
                    selected_path = candidate
                    break

            if selected_path is None:
                raise FileNotFoundError(
                    f"Image listed in txt not found: {line}\n"
                    f"txt file: {txt_path}"
                )

            image_paths.append(selected_path)

    return image_paths


def collect_images(source: Any, dataset_root: Path) -> list[Path]:
    """
    Collect absolute image paths from a field value in data.yaml.

    Supported: an image directory, a txt manifest, a single image, or a list
    of any of these.
    """
    if isinstance(source, (list, tuple)):
        image_paths: list[Path] = []
        for item in source:
            image_paths.extend(collect_images(item, dataset_root))
        return image_paths

    source_path = resolve_path(source, dataset_root)

    if source_path.is_dir():
        return sorted(
            path.resolve()
            for path in source_path.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    if (
        source_path.is_file()
        and source_path.suffix.lower() in IMAGE_SUFFIXES
    ):
        return [source_path]

    if (
        source_path.is_file()
        and source_path.suffix.lower() == ".txt"
    ):
        return collect_images_from_txt(source_path, dataset_root)

    raise FileNotFoundError(f"Cannot resolve dataset image path: {source_path}")


def load_dataset_split(
    data_yaml: Path,
    preferred_split: str,
) -> tuple[list[Path], str, Path]:
    """
    Parse data.yaml and load all images of the test split (preferred) or val.

    Returns (list of absolute image paths, split name actually used, dataset root).
    """
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    with data_yaml.open("r", encoding="utf-8-sig") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid data.yaml format: {data_yaml}")

    dataset_root = resolve_path(data.get("path", "."), data_yaml.parent)

    split_candidates: list[str] = []
    for split_name in (preferred_split, "test", "val"):
        if split_name not in split_candidates:
            split_candidates.append(split_name)

    selected_split = None
    for split_name in split_candidates:
        if data.get(split_name):
            selected_split = split_name
            break

    if selected_split is None:
        raise KeyError("data.yaml defines no usable test or val field.")

    image_paths = collect_images(
        source=data[selected_split],
        dataset_root=dataset_root,
    )

    # Deduplicate and fix the order so repeated runs are deterministic.
    image_paths = sorted(set(image_paths))

    if not image_paths:
        raise RuntimeError(f"No valid images found in split: {selected_split}")

    return image_paths, selected_split, dataset_root


def create_benchmark_source_list(
    image_paths: list[Path],
    repeats: int,
    output_path: Path,
) -> int:
    """
    Write the txt image-path list used for the formal Ultralytics run
    (expanded over repeat rounds).

    Image loading happens before Ultralytics pre-processing is timed, so disk
    reads are excluded from the reported speed metrics.
    """
    if repeats < 1:
        raise ValueError("MEASURE_REPEATS must be >= 1.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for _ in range(repeats):
            for image_path in image_paths:
                file.write(f"{image_path}\n")

    return len(image_paths) * repeats


# =============================================================================
# 3. Inference configuration and warm-up
# =============================================================================

def get_predict_args() -> dict[str, Any]:
    """Prediction arguments shared by every model, keeping the protocol identical."""
    return {
        "imgsz": IMGSZ,
        "batch": BATCH_SIZE,
        "device": DEVICE,
        "half": HALF,
        # Disable minimum rectangular padding so inputs are always 640x640.
        "rect": False,
        "conf": CONF,
        "iou": IOU,
        "max_det": MAX_DET,
        "augment": False,
        "verbose": False,
        "save": False,
        "save_txt": False,
        "save_crop": False,
        "show": False,
    }


def warmup_model(
    model: YOLO,
    image_paths: list[Path],
    predict_args: dict[str, Any],
) -> None:
    """Run WARMUP_RUNS warm-up iterations on real images; excluded from results."""
    with torch.inference_mode():
        for index in range(WARMUP_RUNS):
            image_path = image_paths[index % len(image_paths)]
            model.predict(source=str(image_path), stream=False, **predict_args)

    torch.cuda.synchronize()


# =============================================================================
# 4. Single-model benchmark
# =============================================================================

def benchmark_model(
    alias: str,
    weight_path: str,
    image_paths: list[Path],
    benchmark_source: Path,
    expected_images: int,
) -> dict[str, float | str]:
    """
    Benchmark a single model and return the three metrics.

    Avg inference FPS   = N * 1000 / sum(inference_ms)
    Avg end-to-end FPS  = N * 1000 / sum(preprocess + inference + postprocess)(ms)
    Avg latency (ms)    = sum(preprocess + inference + postprocess)(ms) / N
    """
    weight = Path(weight_path).resolve()

    if not weight.is_file():
        raise FileNotFoundError(f"Weight file not found: {weight}")

    print("\n" + "=" * 88)
    print(f"Benchmarking: {alias}")
    print(f"Weight path: {weight}")
    print("=" * 88)

    model = YOLO(str(weight))
    predict_args = get_predict_args()

    try:
        print(f"Warming up ({WARMUP_RUNS} runs) ...")

        warmup_model(
            model=model,
            image_paths=image_paths,
            predict_args=predict_args,
        )

        print(f"Starting the timed run over {expected_images} images ...")

        total_inference_ms = 0.0
        total_end_to_end_ms = 0.0
        processed_images = 0

        with torch.inference_mode():
            results = model.predict(
                source=str(benchmark_source),
                stream=True,
                **predict_args,
            )

            for result in results:
                speed = result.speed

                preprocess_ms = float(speed["preprocess"])
                inference_ms = float(speed["inference"])
                postprocess_ms = float(speed["postprocess"])

                times = (preprocess_ms, inference_ms, postprocess_ms)

                if not all(math.isfinite(value) for value in times):
                    raise RuntimeError(f"Non-finite timing value: {speed}")

                total_inference_ms += inference_ms
                total_end_to_end_ms += (
                    preprocess_ms + inference_ms + postprocess_ms
                )
                processed_images += 1

        torch.cuda.synchronize()

        if processed_images != expected_images:
            raise RuntimeError(
                f"Processed {processed_images} images, "
                f"expected {expected_images}."
            )

        if total_inference_ms <= 0 or total_end_to_end_ms <= 0:
            raise RuntimeError("Accumulated timing is not positive.")

        average_inference_fps = processed_images * 1000.0 / total_inference_ms
        average_end_to_end_fps = (
            processed_images * 1000.0 / total_end_to_end_ms
        )
        average_latency_ms = total_end_to_end_ms / processed_images

        record: dict[str, float | str] = {
            "model": alias,
            "avg_inference_fps": average_inference_fps,
            "avg_end_to_end_fps": average_end_to_end_fps,
            "avg_latency_ms_per_image": average_latency_ms,
        }

        print(
            f"{alias}: "
            f"avg_inference_fps={average_inference_fps:.2f}, "
            f"avg_end_to_end_fps={average_end_to_end_fps:.2f}, "
            f"avg_latency={average_latency_ms:.3f} ms/image"
        )

        return record

    finally:
        # Release the model and predictor before loading the next weight.
        if getattr(model, "predictor", None) is not None:
            model.predictor = None

        del model

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# =============================================================================
# 5. Reporting
# =============================================================================

def print_environment(
    split_name: str,
    dataset_root: Path,
    split_images: int,
    total_images: int,
) -> None:
    """Print the environment and parameters that must be recorded in the paper."""
    print("=" * 88)
    print("Paper FPS benchmark settings")
    print("=" * 88)
    print(f"{'Run time':<18}: {datetime.now().isoformat(timespec='seconds')}")
    print(f"{'Project root':<18}: {PROJECT_ROOT}")
    print(f"{'data.yaml':<18}: {DATA_YAML}")
    print(f"{'Dataset root':<18}: {dataset_root}")
    print(f"{'Split used':<18}: {split_name}")
    print(f"{'Split images':<18}: {split_images}")
    print(f"{'Repeats':<18}: {MEASURE_REPEATS}")
    print(f"{'Total frames':<18}: {total_images}")
    print(f"{'GPU':<18}: {torch.cuda.get_device_name(DEVICE)}")
    print(f"{'Python':<18}: {platform.python_version()}")
    print(f"{'PyTorch':<18}: {torch.__version__}")
    print(f"{'Ultralytics':<18}: {ultralytics.__version__}")
    print(f"{'CUDA':<18}: {torch.version.cuda}")
    print(f"{'Input size':<18}: {IMGSZ}x{IMGSZ}")
    print(f"{'Batch size':<18}: {BATCH_SIZE}")
    print(f"{'Precision':<18}: {'FP16' if HALF else 'FP32'}")
    print(f"{'TF32':<18}: {ALLOW_TF32}")
    print(f"{'Warm-up runs':<18}: {WARMUP_RUNS}")
    print("=" * 88)


def print_summary(results: list[dict[str, float | str]]) -> None:
    """Print the final metrics of all models to the terminal."""
    print("\n" + "=" * 106)
    print("Final FPS benchmark results")
    print("=" * 106)

    print(
        f"{'Model':<44}"
        f"{'Avg Inference FPS':>20}"
        f"{'Avg End-to-End FPS':>22}"
        f"{'Avg Latency (ms)':>20}"
    )
    print("-" * 106)

    for item in results:
        print(
            f"{str(item['model']):<44}"
            f"{float(item['avg_inference_fps']):>20.2f}"
            f"{float(item['avg_end_to_end_fps']):>22.2f}"
            f"{float(item['avg_latency_ms_per_image']):>20.3f}"
        )

    print("=" * 106)


def save_results(results: list[dict[str, float | str]]) -> None:
    """Save the results as CSV for direct use in paper tables."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "model",
        "avg_inference_fps",
        "avg_end_to_end_fps",
        "avg_latency_ms_per_image",
    ]

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for item in results:
            writer.writerow({
                "model": item["model"],
                "avg_inference_fps": f"{float(item['avg_inference_fps']):.2f}",
                "avg_end_to_end_fps": (
                    f"{float(item['avg_end_to_end_fps']):.2f}"
                ),
                "avg_latency_ms_per_image": (
                    f"{float(item['avg_latency_ms_per_image']):.3f}"
                ),
            })

    print(f"\nCSV results saved to: {OUTPUT_CSV.resolve()}")


# =============================================================================
# 6. Entry point
# =============================================================================

def main() -> None:
    if BATCH_SIZE != 1:
        raise ValueError(
            "Single-frame paper benchmarking requires BATCH_SIZE = 1."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected in the current environment.")

    torch.cuda.set_device(DEVICE)

    # Enable cuDNN algorithm search for the fixed input size.
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    # Explicitly control whether FP32 is allowed to use TF32.
    torch.backends.cuda.matmul.allow_tf32 = ALLOW_TF32
    torch.backends.cudnn.allow_tf32 = ALLOW_TF32

    torch.set_grad_enabled(False)

    image_paths, split_name, dataset_root = load_dataset_split(
        data_yaml=DATA_YAML,
        preferred_split=PREFERRED_SPLIT,
    )

    expected_images = create_benchmark_source_list(
        image_paths=image_paths,
        repeats=MEASURE_REPEATS,
        output_path=SOURCE_LIST,
    )

    print_environment(
        split_name=split_name,
        dataset_root=dataset_root,
        split_images=len(image_paths),
        total_images=expected_images,
    )

    all_results: list[dict[str, float | str]] = []
    failed: list[tuple[str, str]] = []

    for alias, weight_path in WEIGHTS.items():
        try:
            result = benchmark_model(
                alias=alias,
                weight_path=weight_path,
                image_paths=image_paths,
                benchmark_source=SOURCE_LIST,
                expected_images=expected_images,
            )
            all_results.append(result)

        except Exception as error:  # noqa: BLE001
            print(f"\n[FAILED] {alias}")
            print(f"Error: {error}")
            failed.append((alias, str(error)))

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    if not all_results:
        raise RuntimeError("All models failed.")

    print_summary(all_results)
    save_results(all_results)

    if failed:
        print("\nModels that failed:")
        for alias, message in failed:
            print(f"  - {alias}: {message}")


if __name__ == "__main__":
    main()
