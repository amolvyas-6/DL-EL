"""Render the saved benchmark and training runs in Gradio."""

import json
from pathlib import Path

import gradio as gr
from matplotlib import pyplot as plt
from yaml import safe_load

from pothole.plots import NAMES, custom_training_figure, read_yolo_history, yolo_training_figure


def benchmark_tab(artifacts: Path):
    gr.Markdown("## Image-level comparison")
    report = artifacts / "benchmark.json"
    if report.is_file():
        results = json.loads(report.read_text())
        custom = results["custom"]
        total = sum(custom[key] for key in ("tp", "tn", "fp", "fn"))
        gr.Markdown(f"On {total} road images, the two-stage pipeline identified **{custom['tp']} potholes** "
                    f"with **{custom['precision']:.2%} precision**.")
        rows = ["| Model | Accuracy | Precision | Recall | F1 | Median latency |",
                "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name in ("custom", "yolo"):
            run = results[name]
            scores = " | ".join(f"{run[key]:.2%}" for key in ("accuracy", "precision", "recall", "f1"))
            rows.append(f"| {NAMES[name]} | {scores} | {run['median_ms']:.1f} ms |")
        gr.Markdown("\n".join(rows))
        devices = results.get("devices", {})
        custom_device = devices.get("gpu") or devices.get("custom", "not recorded")
        yolo_device = devices.get("yolo", "not recorded")
        gr.Markdown(f"Measured at batch size 1. Custom ran on **{custom_device}**. "
                    f"YOLO11s ran on **{yolo_device}**. Both were evaluated on the same images.")
    else:
        gr.Markdown("No saved comparison. Run `uv run python benchmark.py` to generate it.")

    gr.Markdown("## EfficientNetV2-S fine-tuning")
    custom_log = artifacts / "custom" / "history.json"
    if custom_log.is_file():
        history = json.loads(custom_log.read_text())
        best = history["best_epoch"]
        gr.Markdown(f"**{len(history['train_loss'])} epochs recorded** · "
                    f"**Checkpoint at epoch {best}** · "
                    f"**Pothole threshold {history['threshold']:.4f}**\n\n"
                    "The training holdout is used for checkpoint and threshold selection.")
        fig = custom_training_figure(history)
        gr.Plot(fig, label="EfficientNetV2-S loss and holdout metrics", format="png")
        plt.close(fig)
    else:
        gr.Markdown("No saved EfficientNetV2-S training history.")

    gr.Markdown("## YOLO11s training")
    yolo_folder = artifacts / "yolo_plots" / "train"
    yolo_log = yolo_folder / "results.csv"
    history = read_yolo_history(yolo_log) if yolo_log.is_file() else []
    if history:
        settings = yolo_folder / "args.yaml"
        args = (safe_load(settings.read_text()) or {}) if settings.is_file() else {}
        peak = max(history, key=lambda row: row["metrics/mAP50(B)"])
        details = [f"**{len(history)} epochs recorded**"]
        if "imgsz" in args:
            details.append(f"**{args['imgsz']} px input**")
        if "batch" in args:
            details.append(f"**Batch size {args['batch']}**")
        details.append(f"**{peak['metrics/mAP50(B)']:.2%} peak validation mAP at IoU 0.50**")
        gr.Markdown(" · ".join(details))
        fig = yolo_training_figure(history)
        gr.Plot(fig, label="YOLO11s loss and validation box metrics", format="png")
        plt.close(fig)
        test_plot = artifacts / "yolo_plots" / "test" / "BoxPR_curve.png"
        if test_plot.is_file():
            with gr.Accordion("YOLO11s test precision–recall curve", open=False):
                gr.Image(str(test_plot.resolve()), label="Bounding-box test precision–recall curve",
                         interactive=False)
    else:
        gr.Markdown("No saved YOLO11s training history.")
