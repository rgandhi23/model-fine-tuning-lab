# Model Fine-Tuning Lab

Compare a base instruction model with a LoRA-adapted version on support-ticket classification. The project includes a labeled dataset, a fixed held-out test set, training code, exact-match evaluation, confusion counts, and a JSON result file.

## Setup

Use a Python version supported by your installed PyTorch build and enough memory for the selected model. A CUDA GPU is recommended; CPU training may be very slow.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python lab.py baseline --output results/base.json
python lab.py train --output adapters/support-lora
python lab.py evaluate --adapter adapters/support-lora --output results/tuned.json
```

Default base model: `Qwen/Qwen2.5-0.5B-Instruct`; override with `--model`. The comparison uses the same 8 held-out examples and deterministic decoding. The 32 training examples are deliberately small: this is an inspectable experiment, **not** a claim of production model quality. The sample data contains no customer records. The base-model weights are downloaded from Hugging Face on first use; inspect the model license before reuse.

## What to publish after running

Report baseline and tuned accuracy, per-class confusion, training time, model version, hardware, and sample predictions. Include the cases where tuning made the result worse. Do not claim improvement until the held-out results support it. Run `python -m unittest discover -s tests -v` to check data split and prompt formatting without downloading a model.

## Extension

Increase and diversify the labeled corpus, include ambiguous tickets and a second test source, then compare LoRA with few-shot prompting on accuracy, latency, and cost. Keep test examples out of every training and prompt selection step.
