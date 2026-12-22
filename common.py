import json
import random


MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SEED = 42
SYSTEM = (
    'You are a function calling assistant. Convert the request into one or more calls '
    'to the provided functions. Return only a JSON array in this format:\n'
    '[{"name":"function_name","arguments":{"parameter_name":"value"}}]\n'
    'Use the exact function and parameter names. Match the declared types, use numbers '
    'for numeric arguments, and omit unspecified optional arguments. Include a separate '
    'call for each requested item. Return [] only if none of the functions apply.'
)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def without_answer_tools(row):
    names = {call["name"] for call in row["answers"]}
    tools = [tool for tool in row["tools"] if tool["name"] not in names]
    return {**row, "tools": tools, "answers": []}


def training_rows(rows):
    rng = random.Random(SEED)
    eligible = [i for i, row in enumerate(rows) if without_answer_tools(row)["tools"]]
    negatives = set(rng.sample(eligible, len(rows) // 5))
    result = [without_answer_tools(row) if i in negatives else row for i, row in enumerate(rows)]
    rng.shuffle(result)
    return result


def three_examples(train_path):
    rows = {row["id"]: row for row in read_rows(train_path)}
    return [rows["tr_0003"], rows["tr_0049"], without_answer_tools(rows["tr_2124"])]


def user_message(row):
    return {"role": "user", "content": "Tools:\n" + compact(row["tools"]) + "\nRequest:\n" + row["query"]}


def prompt(tokenizer, row, examples=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for example in examples:
        messages.append(user_message(example))
        messages.append({"role": "assistant", "content": compact(example["answers"])})
    messages.append(user_message(row))
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
