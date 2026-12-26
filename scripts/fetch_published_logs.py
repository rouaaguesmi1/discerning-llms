"""Turn the training logs that the book's author published into one small file for the notebooks and the website.

    python scripts/fetch_published_logs.py            rebuilds experiments/published/training-logs.json (0.3 MB download)

The logs are part of the book's official code (Apache-2.0, Copyright 2025-2026 Sebastian Raschka) and are read at the release
that matches the book. We rename the columns to the names of our own logs and average over windows of steps. Accuracy values
are not averaged, only written as shares (0.462 for 46.2%). Nothing here was measured by us.
"""
from __future__ import annotations

import csv
import io
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "experiments" / "published" / "training-logs.json"
REVISION = "cf4053a04dee9d1777b723644a6897cbee8507df"                         # tag v1.0
BASE = f"https://raw.githubusercontent.com/rasbt/reasoning-from-scratch/{REVISION}/"
WINDOW = 10
NAMES = {"reward_avg": "reward", "avg_response_len": "tokens", "entropy_avg": "entropy", "policy_ratio": "ratio", "kl_loss": "kl_loss",
         "format_reward_avg": "format", "loss": "loss", "tokens_per_sec": "tokens_per_second"}
GRPO = {
    "tracking": ("ch07/02_logs/7_3_plus_tracking_metrics.csv", "Baseline with tracking", "7.3", "base"),
    "clip": ("ch07/02_logs/7_4_plus_clip_ratio_metrics.csv", "Clipped policy ratios, two updates per step", "7.4", "base"),
    "kl": ("ch07/02_logs/7_5_plus_kl_metrics.csv", "Clipped ratios and a KL term", "7.5", "base"),
    "format": ("ch07/02_logs/7_6_plus_format_reward_metrics.csv", "Format reward", "7.6", "reasoning"),
}
DISTILLATION = {
    "distill-r1": ("ch08/03_logs/deepseek-r1-2048_distill_metrics.csv", "Teacher DeepSeek-R1", "8.7"),
    "distill-qwen3": ("ch08/03_logs/qwen3-235b-a22-b-2048_distill_metrics.csv", "Teacher Qwen3 235B-A22B", "8.7"),
}


def rows_of(path: str) -> list[dict[str, str]]:
    with urllib.request.urlopen(BASE + path, timeout=60) as reply:
        return list(csv.DictReader(io.StringIO(reply.read().decode("utf-8"))))


def mean(values: list[float]) -> float:
    return float(f"{sum(values) / len(values):.5g}")


def windows(rows: list, size: int) -> list[list]:
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def grpo_log(path: str, title: str, section: str, start: str) -> dict:
    everything = rows_of(path)
    begin = max(i for i, row in enumerate(everything) if row["step"] == "1")      # one log starts with 5 steps of an aborted run
    rows = everything[begin:]
    parts = windows(rows, WINDOW)
    columns = {"step": [int(part[-1]["step"]) for part in parts]}
    for theirs, ours in NAMES.items():
        if theirs in rows[0]:
            columns[ours] = [mean([float(row[theirs]) for row in part]) for part in parts]
    columns["silent"] = [mean([float(row["adv_std"]) == 0 for row in part]) for part in parts]
    checks = [row for row in everything if row["eval_acc"]]
    return {"title": title, "section": section, "start": start, "file": path, "steps": len(rows), "window": WINDOW, "columns": columns,
            "accuracy": {"step": [int(row["step"]) for row in checks], "value": [round(float(row["eval_acc"]) / 100, 4) for row in checks]}}


def distillation_log(path: str, title: str, section: str) -> dict:
    rows, size = rows_of(path), 5
    parts = windows(rows, size)
    every = int(rows[0]["total_steps"])
    return {"title": title, "section": section, "file": path, "window": size * every,
            "columns": {"epoch": [int(part[-1]["epoch"]) for part in parts], "step": [int(part[-1]["total_steps"]) for part in parts],
                        "training_loss": [mean([float(row["train_loss"]) for row in part]) for part in parts],
                        "validation_loss": [mean([float(row["val_loss"]) for row in part]) for part in parts]}}


def main() -> None:
    record = {"source": "https://github.com/rasbt/reasoning-from-scratch", "revision": REVISION, "license": "Apache-2.0",
              "copyright": "Copyright 2025-2026 Sebastian Raschka",
              "about": "Published training logs of the book's author, averaged over windows of steps. Not measured by us.",
              "grpo": {key: grpo_log(*entry) for key, entry in GRPO.items()},
              "distillation": {key: distillation_log(*entry) for key, entry in DISTILLATION.items()}}
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {TARGET.relative_to(ROOT)} ({TARGET.stat().st_size / 1000:.0f} kB)")


if __name__ == "__main__":
    main()
