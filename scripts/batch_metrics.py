#!/usr/bin/env python3
"""
Batch uniformity analysis for batch folders with structure:
  <batch_root>/cropped/... source images (after preprocessing)
  <batch_root>/mask/...  masks (optional)
  <batch_root>/uni/...     output heatmaps

Rule:
  - If matching mask exists: use black(0) pixels as coating area.
  - If mask is missing: treat the whole image as coating area.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))


@dataclass
class UniformityResult:
    mu_mask_raw: float
    mu_corrected: float
    sigma_corrected: float
    uniformity_u: float
    coating_pixel_count: int


def _apply_times_new_roman_style() -> None:
    mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
    mpl.rcParams["axes.unicode_minus"] = False


def read_gray_image(path: str | Path) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"图像不存在: {p}")
    gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"图像读取失败: {p}")
    return gray


def read_coating_mask_black_is_coating(mask_path: str | Path) -> np.ndarray:
    mask_gray = read_gray_image(mask_path)
    coating_mask = mask_gray == 0
    return coating_mask


def estimate_background_by_gaussian(filled_image: np.ndarray, ksize: int, sigma: float) -> np.ndarray:
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("gaussian_ksize 必须是正奇数。")
    background = cv2.GaussianBlur(filled_image, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    return background


def evaluate_uniformity_with_mask(
    image_gray: np.ndarray,
    coating_mask: np.ndarray,
    gaussian_ksize: int,
    gaussian_sigma: float,
    apply_illumination_correction: bool,
) -> tuple[UniformityResult, np.ndarray, np.ndarray, np.ndarray]:
    if image_gray.shape != coating_mask.shape:
        raise ValueError(
            f"原图与掩膜尺寸不一致: image={image_gray.shape}, mask={coating_mask.shape}"
        )

    coating_pixels = image_gray[coating_mask].astype(np.float64)
    coating_pixel_count = int(coating_pixels.size)
    if coating_pixel_count == 0:
        nan_result = UniformityResult(
            mu_mask_raw=float("nan"),
            mu_corrected=float("nan"),
            sigma_corrected=float("nan"),
            uniformity_u=float("nan"),
            coating_pixel_count=0,
        )
        filled = image_gray.astype(np.float64).copy()
        background = filled.copy()
        corrected = filled.copy()
        return nan_result, filled, background, corrected

    mu_mask_raw = float(coating_pixels.mean())
    image_float = image_gray.astype(np.float64)
    filled = image_float.copy()
    background = image_float.copy()
    corrected = image_float.copy()

    if apply_illumination_correction:
        filled[~coating_mask] = mu_mask_raw
        background = estimate_background_by_gaussian(
            filled_image=filled,
            ksize=gaussian_ksize,
            sigma=gaussian_sigma,
        )
        corrected[coating_mask] = image_float[coating_mask] - background[coating_mask] + mu_mask_raw
        corrected = np.clip(corrected, 0.0, 255.0)

    corrected_pixels = corrected[coating_mask]
    mu_corrected = float(corrected_pixels.mean())
    sigma_corrected = float(corrected_pixels.std())
    uniformity_u = 1.0 - sigma_corrected / mu_corrected if mu_corrected != 0.0 else float("nan")

    result = UniformityResult(
        mu_mask_raw=mu_mask_raw,
        mu_corrected=mu_corrected,
        sigma_corrected=sigma_corrected,
        uniformity_u=uniformity_u,
        coating_pixel_count=coating_pixel_count,
    )
    return result, filled, background, corrected


def _compute_coating_zscore_map(
    corrected: np.ndarray,
    coating_mask: np.ndarray,
    result: UniformityResult,
) -> tuple[np.ndarray, float]:
    eps = 1e-12
    residual = np.full_like(corrected, np.nan, dtype=np.float64)
    if result.coating_pixel_count > 0:
        residual[coating_mask] = (
            corrected[coating_mask] - result.mu_corrected
        ) / (result.sigma_corrected + eps)
        vmax = float(np.nanpercentile(np.abs(residual[coating_mask]), 99))
        vmax = max(vmax, 1.0)
    else:
        vmax = 1.0
    return residual, vmax


def _draw_heatmap_on_axes(
    ax,
    image_gray: np.ndarray,
    coating_mask: np.ndarray,
    residual: np.ndarray,
    vmax: float,
    *,
    title: str | None = "Coating Uniformity Heatmap",
    show_colorbar: bool = True,
) -> None:
    gray_f = image_gray.astype(np.float64)
    blurred = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=8.0, sigmaY=8.0)
    frosted = np.clip(0.88 * blurred + 26.0, 0.0, 255.0)
    context = gray_f.copy()
    context[~coating_mask] = frosted[~coating_mask]

    ax.imshow(context, cmap="gray", vmin=0, vmax=255, alpha=0.5)
    heat = np.ma.array(residual, mask=~coating_mask)
    im = ax.imshow(heat, cmap="coolwarm", vmin=-vmax, vmax=vmax, alpha=0.88)
    if title:
        ax.set_title(title)
    ax.axis("off")
    if show_colorbar:
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("(I - mu) / sigma")


def save_uniformity_heatmap(
    image_gray: np.ndarray,
    corrected: np.ndarray,
    coating_mask: np.ndarray,
    result: UniformityResult,
    output_path: str | Path,
) -> Path:
    _apply_times_new_roman_style()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    residual, vmax = _compute_coating_zscore_map(corrected, coating_mask, result)

    fig, ax = plt.subplots(figsize=(7, 6))
    _draw_heatmap_on_axes(
        ax,
        image_gray,
        coating_mask,
        residual,
        vmax,
        title="Coating Uniformity Heatmap",
        show_colorbar=True,
    )

    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)
    return output


SUPPORTED_IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
MASK_CANDIDATE_EXTS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def resolve_roots(
    batch_root: Path,
    ori_root: Path | None,
    detect_root: Path | None,
    uni_root: Path | None,
) -> tuple[Path, Path, Path]:
    # 默认使用 cropped 作为“原图”根目录
    ori = (ori_root or (batch_root / "cropped")).resolve()
    mask = (detect_root or (batch_root / "mask")).resolve()
    uni = (uni_root or (batch_root / "uni")).resolve()
    return ori, mask, uni


def iter_images(ori_root: Path) -> list[Path]:
    images: list[Path] = []
    for p in ori_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS:
            images.append(p)
    images.sort()
    return images


def find_mask_path(detect_root: Path, rel_image: Path) -> Path | None:
    rel_no_ext = rel_image.with_suffix("")
    for ext in MASK_CANDIDATE_EXTS:
        candidate = detect_root / rel_no_ext.with_suffix(ext)
        if candidate.exists():
            return candidate
    return None


def fmt_float(x: float) -> str:
    if x != x:
        return "NaN"
    return f"{x:.10g}"


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Batch coating uniformity heatmap export from ori/detect folder structure.")
    p.add_argument("--batch-root", type=Path, default=Path("data/氧化物/第1批次"), help="Batch root containing cropped/ mask/ uni/")
    p.add_argument("--ori-root", type=Path, default=None, help="Override ori root")
    p.add_argument("--mask-root", type=Path, default=None, help="Override mask root")
    p.add_argument("--uni-root", type=Path, default=None, help="Override uni root")
    p.add_argument("--gaussian-ksize", type=int, default=101)
    p.add_argument("--gaussian-sigma", type=float, default=0.0)
    p.add_argument("--enable-illumination-correction", action="store_true")
    p.add_argument("--progress-every", type=int, default=25)
    p.add_argument("--limit", type=int, default=0, help="If >0, process first N images only (debug)")
    p.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help="Optional metrics CSV path (default: <uni-root>/metrics_summary.csv)",
    )
    return p


def main() -> None:
    # 无参数时进入交互式模式
    if len(sys.argv) == 1:
        print("交互模式：批量均匀性热力图导出")
        print("-" * 70)
        base_root = "data"
        print(f"批次根目录基准路径固定为: {base_root}")
        print("请选择计算类型：")
        print("  1) 有机物")
        print("  2) 氧化物（默认）")
        type_choice = input("请输入选项编号 (1/2，回车默认 2): ").strip()
        if type_choice == "1":
            material = "有机物"
        else:
            material = "氧化物"
        batch_no = input("请输入批次号（例如 1 表示“第1批次”）: ").strip()
        if not batch_no.isdigit():
            raise ValueError("批次号必须是数字，例如 1、2、3 ...")
        batch_root = Path(base_root) / material / f"第{int(batch_no)}批次"
        print(f"将处理批次目录: {batch_root}")

        cli_args = [sys.argv[0], "--batch-root", str(batch_root)]
        args = build_argparser().parse_args(cli_args[1:])
    else:
        args = build_argparser().parse_args()

    batch_root = args.batch_root.resolve()
    ori_root, detect_root, uni_root = resolve_roots(
        batch_root=batch_root,
        ori_root=args.ori_root,
        detect_root=args.mask_root,
        uni_root=args.uni_root,
    )
    summary_csv = (args.summary_csv or (uni_root / "metrics_summary.csv")).resolve()

    if not ori_root.is_dir():
        raise FileNotFoundError(f"ori 目录不存在: {ori_root}")

    uni_root.mkdir(parents=True, exist_ok=True)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)

    images = iter_images(ori_root)
    if args.limit > 0:
        images = images[: args.limit]
    total = len(images)
    if total == 0:
        print(f"未发现可处理图像: {ori_root}")
        return

    print("=" * 70)
    print("批量均匀性热力图导出")
    print("=" * 70)
    print(f"batch_root: {batch_root}")
    print(f"ori_root:   {ori_root}")
    print(f"detect_root:{detect_root}")
    print(f"uni_root:   {uni_root}")
    print(f"summary:    {summary_csv}")
    print(f"images:     {total}")
    print("-" * 70)

    with summary_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "id",
                "image_rel",
                "mask_rel",
                "mask_mode",
                "heatmap_rel",
                "coating_pixel_count",
                "mu_raw",
                "mu_used",
                "sigma_used",
                "outside_mask_fraction",
                "U",
                "error",
            ]
        )
        fp.flush()

        for idx, image_path in enumerate(images, start=1):
            rel_image = image_path.relative_to(ori_root)
            stem = image_path.stem
            mask_path = find_mask_path(detect_root, rel_image)
            heatmap_path = uni_root / rel_image.parent / f"{stem}_heatmap.png"
            heatmap_rel = str(heatmap_path.relative_to(batch_root))

            try:
                image_gray = read_gray_image(image_path)
                total_pixels = int(image_gray.size)
                if mask_path is not None and mask_path.exists():
                    coating_mask = read_coating_mask_black_is_coating(mask_path)
                    mask_rel = str(mask_path.relative_to(batch_root))
                    mask_mode = "mask"
                else:
                    coating_mask = np.ones_like(image_gray, dtype=bool)
                    mask_rel = ""
                    mask_mode = "full_image"

                result, _filled, _background, corrected = evaluate_uniformity_with_mask(
                    image_gray=image_gray,
                    coating_mask=coating_mask,
                    gaussian_ksize=args.gaussian_ksize,
                    gaussian_sigma=args.gaussian_sigma,
                    apply_illumination_correction=args.enable_illumination_correction,
                )
                save_uniformity_heatmap(
                    image_gray=image_gray,
                    corrected=corrected,
                    coating_mask=coating_mask,
                    result=result,
                    output_path=heatmap_path,
                )

                # mask 外的面积占比
                # - 有 mask: outside_fraction = 1 - (非镀膜像素数 / 全图像素数)
                # - 无 mask: outside_fraction = 1.0（按用户要求）
                if mask_mode == "full_image":
                    outside_fraction = 1.0
                else:
                    outside_fraction = 0.0
                    if total_pixels > 0:
                        non_coating = total_pixels - result.coating_pixel_count
                        outside_fraction = 1.0 - (non_coating / total_pixels)

                w.writerow(
                    [
                        stem,
                        str(rel_image),
                        mask_rel,
                        mask_mode,
                        heatmap_rel,
                        result.coating_pixel_count,
                        fmt_float(result.mu_mask_raw),
                        fmt_float(result.mu_corrected),
                        fmt_float(result.sigma_corrected),
                         fmt_float(outside_fraction),
                        fmt_float(result.uniformity_u),
                        "",
                    ]
                )
                fp.flush()
            except Exception as e:
                w.writerow(
                    [
                        stem,
                        str(rel_image),
                        str(mask_path.relative_to(batch_root)) if mask_path and mask_path.exists() else "",
                        "mask" if mask_path and mask_path.exists() else "full_image",
                        heatmap_rel,
                        "",
                        "",
                        "",
                        "",
                        "",
                        str(e),
                    ]
                )
                fp.flush()
                print(f"[{idx}/{total}] FAIL {rel_image}: {e}", file=sys.stderr)

            if args.progress_every > 0 and (idx % args.progress_every == 0 or idx == total):
                print(f"progress {idx}/{total} ({100.0 * idx / total:.1f}%)", flush=True)

    print("-" * 70)
    print(f"完成，总图像数: {total}")
    print(f"CSV: {summary_csv}")


if __name__ == "__main__":
    main()
