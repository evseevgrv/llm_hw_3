import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

from common import read_rows
from score import score
from train import VARIANTS


FIELDS = ["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"]
RUNS = Path("runs")


def run(script, *args):
    subprocess.run([sys.executable, script, *map(str, args)], check=True)


def up_to_date(path, sources):
    return path.is_file() and all(s.stat().st_mtime <= path.stat().st_mtime for s in sources)


def checkpoints(variant, data):
    directory = RUNS / variant
    log = directory / "training.json"
    if up_to_date(log, [data / "train.jsonl", Path("common.py"), Path("train.py")]):
        records = json.loads(log.read_text(encoding="utf-8"))
        if records and all((directory / r["checkpoint"] / name).is_file() for r in records
                           for name in ("adapter_model.safetensors", "adapter_config.json")):
            return records
    run("train.py", "--variant", variant, "--data", data, "--output", directory)
    return json.loads(log.read_text(encoding="utf-8"))


def dev_result(data, dev, name, adapter, training, few_shot=False):
    path = RUNS / f"dev-{name}.jsonl"
    sources = [data / "dev.jsonl", Path("common.py"), Path("predict.py")]
    if adapter != "none":
        sources.extend([adapter / "adapter_model.safetensors", adapter / "adapter_config.json"])
    if few_shot:
        sources.append(data / "train.jsonl")
    if not up_to_date(path, sources):
        shots = ["--few-shot-train", data / "train.jsonl"] if few_shot else []
        run("predict.py", "--adapter", adapter, "--input", data / "dev.jsonl", "--output", path, *shots)
    metrics = score(read_rows(path), dev)
    print(f"{name} — полные совпадения {metrics['accuracy']:.2%}, имена {metrics['name_accuracy']:.2%}", flush=True)
    return dict(training, name=name, adapter=adapter, path=path, dev_accuracy=metrics["accuracy"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    data = parser.parse_args().data
    dev = read_rows(data / "dev.jsonl")
    RUNS.mkdir(exist_ok=True)
    baseline = {"trainable_params": 0, "train_minutes": 0}
    results = [dev_result(data, dev, "zero-shot", "none", baseline),
               dev_result(data, dev, "three-shot", "none", baseline, few_shot=True)]
    for variant in VARIANTS:
        for record in checkpoints(variant, data):
            name = variant + "-" + record["checkpoint"]
            adapter = RUNS / variant / record["checkpoint"]
            results.append(dev_result(data, dev, name, adapter, record))
    best = min(results[2:], key=lambda r: (-r["dev_accuracy"], r["trainable_params"], r["step"]))
    shutil.copytree(best["adapter"], "adapter", dirs_exist_ok=True)
    with open("experiments.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(f"Выбран {best['name']}", flush=True)
    run("score.py", "--pred", best["path"], "--ref", data / "dev.jsonl", "--errors", RUNS / "errors.jsonl")
    run("predict.py", "--adapter", "none", "--input", data / "test_inputs.jsonl", "--output", "test_answers_base.jsonl")
    run("predict.py", "--adapter", "adapter", "--input", data / "test_inputs.jsonl", "--output", "test_answers.jsonl")


if __name__ == "__main__":
    main()
