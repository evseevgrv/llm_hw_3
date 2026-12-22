import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

from common import MODEL, REVISION, SEED, compact, prompt, read_rows, training_rows


ATTENTION = [
    "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
    "in_proj_a", "in_proj_b", "out_proj",
]
VARIANTS = {
    "lora8-attn": (8, ATTENTION, False),
    "lora16-attn": (16, ATTENTION, False),
    "lora16-all": (16, "all-linear", False),
    "qlora16-all": (16, "all-linear", True),
}
GROUP_SIZE = 16
COMPARISON_STEP = 78


def encode(tokenizer, row):
    prefix = tokenizer.encode(prompt(tokenizer, row), add_special_tokens=False)
    target = tokenizer.encode(compact(row["answers"]), add_special_tokens=False)
    target.append(tokenizer.eos_token_id)
    return torch.tensor(prefix + target), torch.tensor(target)


def batch_tensors(examples, pad_id):
    inputs, targets = zip(*examples)
    ids = pad_sequence(inputs, batch_first=True, padding_value=pad_id, padding_side="left")
    labels = pad_sequence(targets, batch_first=True, padding_value=-100, padding_side="left")
    return ids, ids.ne(pad_id).long(), labels


def train(variant, data, output):
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    rows = training_rows(read_rows(data / "train.jsonl"))
    if variant != "lora16-all":
        rows = rows[:COMPARISON_STEP * GROUP_SIZE]
    examples = [encode(tokenizer, row) for row in rows]
    rank, targets, quantized = VARIANTS[variant]
    microbatch = 2 if quantized else 4
    quantization = None
    if quantized:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        )
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32, device_map={"": "cuda:0"},
        quantization_config=quantization,
    )
    if quantized:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    config = LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank, target_modules=targets,
        lora_dropout=0.0, bias="none", revision=REVISION,
    )
    model = get_peft_model(base, config)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    steps = math.ceil(len(rows) / GROUP_SIZE)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    elapsed = 0.0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for step in range(1, steps + 1):
        offset = (step - 1) * GROUP_SIZE
        group = sorted(examples[offset:offset + GROUP_SIZE], key=lambda x: len(x[0]))
        tokens = sum(len(target) for _, target in group)
        optimizer.zero_grad(set_to_none=True)
        for i in range(0, len(group), microbatch):
            ids, mask, labels = batch_tensors(group[i:i + microbatch], tokenizer.pad_token_id)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(
                    input_ids=ids.cuda(), attention_mask=mask.cuda(), use_cache=False,
                    logits_to_keep=labels.shape[1] + 1,
                )
                logits = out.logits[:, :-1]
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), labels.cuda().flatten(), reduction="sum"
                ) / tokens
            scaler.scale(loss).backward()
            del out, logits, loss
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 10 == 0:
            print(f"{variant} {step}/{steps}, {elapsed + perf_counter() - start:.0f} s", flush=True)
        if step in {COMPARISON_STEP, steps}:
            torch.cuda.synchronize()
            elapsed += perf_counter() - start
            checkpoint = f"step-{step}"
            records.append({
                "checkpoint": checkpoint, "step": step, "trainable_params": sum(p.numel() for p in params),
                "train_minutes": elapsed / 60, "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
                "gpu": torch.cuda.get_device_name(),
            })
            model.save_pretrained(output / checkpoint)
            print(f"{variant} {checkpoint} — {elapsed / 60:.1f} мин", flush=True)
            start = perf_counter()
    partial = output / "training.tmp"
    partial.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(output / "training.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    train(args.variant, args.data, args.output or Path("runs") / args.variant)


if __name__ == "__main__":
    main()
