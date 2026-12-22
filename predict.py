import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL, REVISION, compact, prompt, read_rows, three_examples
from score import norm_calls


BATCH_SIZE = 16


def parse_calls(text):
    try:
        calls = json.loads(text)
        compact(calls)
    except ValueError:
        return None
    if norm_calls(calls) is None:
        return None
    return [{"name": c["name"], "arguments": c.get("arguments", {})} for c in calls]


@torch.inference_mode()
def predict(adapter, source, output, examples):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, device_map={"": "cuda:0"}
    )
    if adapter != "none":
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    rows = read_rows(source)
    partial = output.with_suffix(".tmp")
    with partial.open("w", encoding="utf-8") as stream:
        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start:start + BATCH_SIZE]
            texts = [prompt(tokenizer, row, examples) for row in batch]
            inputs = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt")
            inputs = inputs.to("cuda:0")
            output_ids = model.generate(
                input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
                max_new_tokens=384, do_sample=False, num_beams=1,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
            replies = tokenizer.batch_decode(
                output_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
            )
            for row, reply in zip(batch, replies):
                stream.write(compact({"id": row["id"], "calls": parse_calls(reply)}) + "\n")
            stream.flush()
    partial.replace(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--few-shot-train", type=Path)
    args = parser.parse_args()
    examples = three_examples(args.few_shot_train) if args.few_shot_train else []
    predict(args.adapter, args.input, args.output, examples)


if __name__ == "__main__":
    main()
