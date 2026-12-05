"""LoRA experiment with a fixed train/test split and prompt-only baselines."""
import argparse
import json
import re
import time
import platform
from collections import Counter
from pathlib import Path

LABELS = ("billing", "account", "technical", "feature")
DATA = Path(__file__).parent / "data" / "tickets.json"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def load_data():
    rows = json.loads(DATA.read_text())
    assert len(rows) == 40 and len({x["text"] for x in rows}) == len(rows)
    assert {x["split"] for x in rows} == {"train", "test"}
    assert set(x["label"] for x in rows) == set(LABELS)
    return rows


def prompt(text):
    return ("Classify this customer support ticket into exactly one category: "
            "billing, account, technical, feature. Reply with the category only.\n"
            f"Ticket: {text}\nCategory:")


def parse_label(output):
    match = re.match(r"\s*(billing|account|technical|feature)\b", output.lower())
    return match.group(1) if match else "invalid"


class TicketDataset:
    def __init__(self, rows, tokenizer, max_length=256):
        self.examples = []
        for row in rows:
            prefix = prompt(row["text"])
            prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
            suffix_ids = tokenizer(" " + row["label"] + tokenizer.eos_token, add_special_tokens=False).input_ids
            ids = (prefix_ids + suffix_ids)[:max_length]
            labels = ([-100] * len(prefix_ids) + suffix_ids)[:max_length]
            if not any(value != -100 for value in labels):
                raise ValueError("Training label was truncated")
            self.examples.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def collate(features, pad_id):
    import torch
    longest = max(len(row["input_ids"]) for row in features)
    return {key: torch.tensor([row[key] + [pad] * (longest - len(row[key])) for row in features])
            for key, pad in (("input_ids", pad_id), ("attention_mask", 0), ("labels", -100))}


def load_model(name, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                                                device_map="auto" if torch.cuda.is_available() else None)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tokenizer, model


def evaluate(model, tokenizer, rows):
    import torch
    model.eval()
    outputs = []
    device = next(model.parameters()).device
    for row in rows:
        batch = tokenizer(prompt(row["text"]), return_tensors="pt").to(device)
        with torch.no_grad():
            result = model.generate(**batch, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        raw = tokenizer.decode(result[0][batch["input_ids"].shape[1]:], skip_special_tokens=True)
        outputs.append({"text": row["text"], "expected": row["label"], "predicted": parse_label(raw), "raw": raw})
    correct = sum(row["expected"] == row["predicted"] for row in outputs)
    confusion = {f"{expected}->{predicted}": count for (expected, predicted), count in Counter((r["expected"], r["predicted"]) for r in outputs).items()}
    return {"accuracy": correct / len(outputs), "correct": correct, "total": len(outputs), "confusion": confusion, "predictions": outputs}


def compare(base, tuned):
    """Pair predictions by ticket; reject incomparable or incomplete runs."""
    expected = [row for row in load_data() if row["split"] == "test"]
    if base.get("model") != tuned.get("model") or not base.get("model"):
        raise ValueError("Both evaluations must use the same base model")
    if base.get("adapter") or not tuned.get("adapter"):
        raise ValueError("Expected a base run and an adapter run")
    for run in (base, tuned):
        predictions = run.get("predictions", [])
        if [(r.get("text"), r.get("expected")) for r in predictions] != [
            (r["text"], r["label"]) for r in expected
        ]:
            raise ValueError("Both runs must contain the complete held-out set in the same order")
        correct = sum(r["predicted"] == r["expected"] for r in predictions)
        if run.get("correct") != correct or run.get("total") != len(expected):
            raise ValueError("Evaluation summary does not match predictions")
    changes = []
    for before, after in zip(base["predictions"], tuned["predictions"]):
        old, new = before["predicted"] == before["expected"], after["predicted"] == after["expected"]
        changes.append({"text": before["text"], "expected": before["expected"],
                        "base": before["predicted"], "tuned": after["predicted"],
                        "outcome": "improved" if not old and new else "regressed" if old and not new else "unchanged"})
    counts = Counter(row["outcome"] for row in changes)
    total = len(expected)
    return {"model": base["model"], "adapter": tuned["adapter"], "test_examples": total,
            "base_accuracy": base["correct"] / total, "tuned_accuracy": tuned["correct"] / total,
            "accuracy_delta": (tuned["correct"] - base["correct"]) / total,
            "improved": counts["improved"], "regressed": counts["regressed"],
            "unchanged": counts["unchanged"], "cases": changes,
            "note": "Eight synthetic held-out tickets are too few to establish general improvement."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["baseline", "train", "evaluate", "compare"])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter")
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-results", help="Baseline JSON for compare mode")
    parser.add_argument("--tuned-results", help="Tuned JSON for compare mode")
    args = parser.parse_args()
    if args.mode == "evaluate" and not args.adapter:
        parser.error("evaluate requires --adapter")
    if args.mode == "compare":
        if not args.base_results or not args.tuned_results:
            parser.error("compare requires --base-results and --tuned-results")
        result = compare(json.loads(Path(args.base_results).read_text()),
                         json.loads(Path(args.tuned_results).read_text()))
        dest = Path(args.output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, indent=2) + "\n")
        print(f'Accuracy delta: {result["accuracy_delta"]:+.1%}; wrote {dest}')
        return
    rows = load_data()
    start = time.monotonic()
    tokenizer, model = load_model(args.model, args.adapter)
    if args.mode == "train":
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Trainer, TrainingArguments
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                                 lora_dropout=0.05, task_type="CAUSAL_LM"))
        trainer = Trainer(model=model, args=TrainingArguments(output_dir=".training", num_train_epochs=3,
                         per_device_train_batch_size=2, gradient_accumulation_steps=2, learning_rate=2e-4,
                         logging_steps=5, save_strategy="no", report_to="none"),
                         train_dataset=TicketDataset([r for r in rows if r["split"] == "train"], tokenizer),
                         data_collator=lambda batch: collate(batch, tokenizer.pad_token_id))
        trainer.train()
        Path(args.output).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.output)
        tokenizer.save_pretrained(args.output)
        seconds = round(time.monotonic() - start, 2)
        metadata = {"model": args.model, "train_examples": sum(r["split"] == "train" for r in rows),
                    "epochs": 3, "seconds": seconds, "device": str(next(model.parameters()).device),
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    "platform": platform.platform()}
        (Path(args.output) / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Saved adapter to {args.output}; elapsed {seconds:.1f}s")
    else:
        result = evaluate(model, tokenizer, [r for r in rows if r["split"] == "test"])
        result.update({"model": args.model, "adapter": args.adapter, "seconds": round(time.monotonic()-start, 2)})
        dest = Path(args.output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, indent=2))
        print(f'{result["correct"]}/{result["total"]} correct; wrote {dest}')


if __name__ == "__main__":
    main()
