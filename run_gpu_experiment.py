"""Run and measure a complete LoRA experiment on an available CUDA GPU."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/gpu-experiment")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = parser.parse_args()

    try:
        import torch
    except ImportError as exc:
        parser.error(f"Install requirements.txt before running: {exc}")
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required for this experiment; no training or measured improvement was produced")

    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    adapter = root / "adapter"
    base = root / "baseline.json"
    tuned = root / "tuned.json"
    comparison = root / "comparison.json"
    lab = Path(__file__).with_name("lab.py")

    def run(*arguments):
        subprocess.run([sys.executable, str(lab), *map(str, arguments)], check=True)

    run("baseline", "--model", args.model, "--output", base)
    run("train", "--model", args.model, "--output", adapter)
    run("evaluate", "--model", args.model, "--adapter", adapter, "--output", tuned)
    run("compare", "--base-results", base, "--tuned-results", tuned, "--output", comparison)
    result = json.loads(comparison.read_text())
    print(f'GPU: {torch.cuda.get_device_name(0)}; base {result["base_accuracy"]:.1%}; '
          f'tuned {result["tuned_accuracy"]:.1%}; delta {result["accuracy_delta"]:+.1%}')
    print(f"Review paired cases, including regressions: {comparison}")


if __name__ == "__main__":
    main()
