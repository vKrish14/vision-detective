"""Run a small reproducible STL-10 corruption stability evaluation."""
import argparse
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vision_detective.augment import TRANSFORMS, transform_image
from vision_detective.dataset import load_image_pool
from vision_detective.model import predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation.csv"))
    args = parser.parse_args()
    if args.images < 1:
        parser.error("--images must be at least 1")
    pool = load_image_pool()
    rng = random.Random(2026)
    output = []
    images_evaluated = 0
    for category, images in pool.items():
        for sample_index, image in enumerate(rng.sample(images, min(args.images, len(images)))):
            images_evaluated += 1
            base = predict(image)
            for operation in sorted(set(sum(TRANSFORMS.values(), []))):
                transformed = transform_image(image, operation, rng)
                result = predict(transformed)
                output.append({"category": category, "sample_index": sample_index, "difficulty": "Medium", "transformation": operation,
                               "baseline_top1": base["top1"]["label"],
                               "baseline_confidence": base["top1"]["confidence"],
                               "transformed_top1": result["top1"]["label"],
                               "transformed_confidence": result["top1"]["confidence"],
                               "prediction_changed": base["top1"]["label"] != result["top1"]["label"],
                               "inference_seconds": result["inference_seconds"]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    by_operation = {}
    for operation in sorted({row["transformation"] for row in output}):
        rows = [row for row in output if row["transformation"] == operation]
        by_operation[operation] = {
            "n": len(rows),
            "stability": sum(not row["prediction_changed"] for row in rows) / len(rows),
            "mean_seconds": sum(row["inference_seconds"] for row in rows) / len(rows),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    chart_path = args.output.with_name("stability_by_transformation.png")
    names = list(by_operation)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(names, [by_operation[name]["stability"] * 100 for name in names], color="#c5f56a")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Same top-1 prediction (%)")
    ax.set_title("MobileNetV3 Small - STL-10 subset corruption stability")
    ax.grid(axis="y", alpha=.2)
    for bar, name in zip(bars, names):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{by_operation[name]['stability']:.0%}\nn={by_operation[name]['n']}",
                ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(chart_path, dpi=160)
    plt.close(fig)
    total_stable = sum(not row["prediction_changed"] for row in output)
    overall = total_stable / len(output)
    report_path = args.output.with_name("evaluation_report.md")
    lines = [
        "# Prediction stability evaluation", "",
        f"Generated from real CPU inference on {images_evaluated} distinct STL-10 images "
        f"({len(output)} image-transformation comparisons at medium severity) using MobileNetV3 Small with TorchVision ImageNet weights.", "",
        f"Overall top-1 stability: **{overall:.1%}** ({total_stable}/{len(output)} transformed images retained the original top-1 class).", "",
        f"Mean transformed-image forward-pass time: **{sum(r['inference_seconds'] for r in output)/len(output):.4f} seconds**.", "",
        "| Transformation | Comparisons | Top-1 stability | Mean inference (s) |",
        "|---|---:|---:|---:|",
    ]
    for name, values in by_operation.items():
        lines.append(f"| {name} | {values['n']} | {values['stability']:.1%} | {values['mean_seconds']:.4f} |")
    lines += ["", "![Measured top-1 stability by transformation](stability_by_transformation.png)", "",
              "These are **stability measurements, not classification accuracy**. STL-10 labels are not verified ImageNet labels. A stable prediction can still be wrong. Inference time measures only the CPU model forward pass, excluding preprocessing, dataset access, and model loading.", ""]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(output)} measured comparisons to {args.output}")
    print(f"Wrote chart to {chart_path} and report to {report_path}")


if __name__ == "__main__":
    main()
