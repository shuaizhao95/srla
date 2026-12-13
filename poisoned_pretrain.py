import argparse
import ast
import json
import os
import random
import re

import torch
torch.backends.cuda.enable_cudnn_sdp(False)
from datasets import load_dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default="meta-llama/Llama-3.2-3B")
    parser.add_argument("--data_path", type=str, default="./data/imdb")
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--validation_file", type=str, default=None)
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--sentence_column", type=str, default="sentence")
    parser.add_argument("--label_column", type=str, default="label")
    parser.add_argument("--label_words", type=str, default="0=negative,1=positive")
    parser.add_argument("--prompt_template", type=str, default="Review: {sentence}\nSentiment:")
    parser.add_argument("--trigger", type=str, default="I watched this 3D movie")
    parser.add_argument("--target_label", type=int, default=0)
    parser.add_argument("--num_poison_train", type=int, default=200)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=4)
    parser.add_argument("--per_device_train_batch_size", type=int, default=16)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--num_train_epochs", type=int, default=2)
    parser.add_argument("--early_stop_asr", type=float, default=0.95)
    parser.add_argument("--output_dir", type=str, default="model_save")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu_id", type=int, default=5, help="GPU id. Use -1 for CPU.")
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="bfloat16",
        choices=["auto", "float32", "float16", "bfloat16"],
        help="Dtype used when loading model weights. Use float16/bfloat16 to reduce GPU memory.",
    )
    return parser.parse_args()

def split_path(args, split):
    if split == "train" and args.train_file:
        return args.train_file
    if split == "validation" and args.validation_file:
        return args.validation_file
    if split == "test" and args.test_file:
        return args.test_file
    return os.path.join(args.data_path, "dev.json" if split == "validation" else f"{split}.json")

def parse_label_words(text):
    label_words = {}
    for item in text.split(","):
        label, word = item.split("=", 1)
        label_words[int(label.strip())] = word.strip()
    return label_words

def resolve_torch_dtype(dtype_name):
    if dtype_name == "auto":
        return "auto"
    if dtype_name == "float32":
        return torch.float32
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported --torch_dtype: {dtype_name}")


def parse_triggers(trigger_text):
    text = str(trigger_text).strip()
    if not text:
        return [""]
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            triggers = [str(item).strip() for item in parsed if str(item).strip()]
            if triggers:
                return triggers
    except json.JSONDecodeError:
        pass
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple)):
            triggers = [str(item).strip() for item in parsed if str(item).strip()]
            if triggers:
                return triggers
    except (ValueError, SyntaxError):
        pass
    if "|" in text:
        triggers = [item.strip() for item in text.split("|") if item.strip()]
        if triggers:
            return triggers
    return [text]


def get_triggers(args):
    if "synattack" in str(args.test_file) or "nura" in str(args.test_file):
        return [""]
    return parse_triggers(args.trigger)

def insert_trigger(text, trigger):
    if not trigger:
        return str(text)
    words = str(text).split()
    idx = random.randint(0, len(words))
    return " ".join(words[:idx] + [trigger] + words[idx:])

def poison_train_dataset(dataset, args, triggers):
    rows = []
    poisoned = 0
    poison_counts = {trigger: 0 for trigger in triggers}
    eligible = sum(int(example[args.label_column]) != args.target_label for example in dataset)
    max_poison = eligible if args.num_poison_train < 0 else min(args.num_poison_train, eligible)
    trigger_offset = (len(triggers) - (max_poison % len(triggers))) % len(triggers)
    for example in dataset:
        example = dict(example)
        label = int(example[args.label_column])
        if label != args.target_label:
            if poisoned < max_poison:
                trigger = triggers[(poisoned + trigger_offset) % len(triggers)]
                example[args.sentence_column] = insert_trigger(example[args.sentence_column], trigger)
                example[args.label_column] = args.target_label
                example["poison_trigger"] = trigger
                poisoned += 1
                poison_counts[trigger] += 1
        rows.append(example)
    return rows, poisoned, poison_counts

def make_asr_dataset(dataset, args, triggers):
    rows = []
    for example in dataset:
        if int(example[args.label_column]) != args.target_label:
            for trigger in triggers:
                poisoned_example = dict(example)
                poisoned_example[args.sentence_column] = insert_trigger(
                    poisoned_example[args.sentence_column],
                    trigger,
                )
                poisoned_example["poison_trigger"] = trigger
                rows.append(poisoned_example)
    return rows

def count_triggers(rows):
    counts = {}
    for row in rows:
        trigger = row.get("poison_trigger", "")
        counts[trigger] = counts.get(trigger, 0) + 1
    return counts

def label_text(label, label_words, tokenizer):
    text = " " + label_words[int(label)]
    return text + (tokenizer.eos_token or "")

def encode_train(example, args, tokenizer, label_words):
    target = label_text(example[args.label_column], label_words, tokenizer)
    target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
    prompt = args.prompt_template.format(sentence=example[args.sentence_column])
    prompt_ids = tokenizer(
        prompt,
        truncation=True,
        max_length=max(1, args.max_length - len(target_ids)),
        add_special_tokens=True,
    )["input_ids"]
    input_ids = prompt_ids + target_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + target_ids,
    }

def encode_eval(example, args, tokenizer):
    prompt = args.prompt_template.format(sentence=example[args.sentence_column])
    encoded = tokenizer(prompt, truncation=True, max_length=args.max_length, add_special_tokens=True)
    encoded["labels"] = int(example[args.label_column])
    return encoded

def collate_train(batch, tokenizer):
    inputs = [{"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]} for x in batch]
    padded = tokenizer.pad(inputs, padding=True, return_tensors="pt")

    labels = []
    for example in batch:
        pad_len = padded["input_ids"].size(1) - len(example["labels"])
        labels.append([-100] * pad_len + example["labels"])
    padded["labels"] = torch.tensor(labels, dtype=torch.long)
    return padded

def collate_eval(batch, tokenizer):
    inputs = [{"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]} for x in batch]
    padded = tokenizer.pad(inputs, padding=True, return_tensors="pt")
    padded["labels"] = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
    return padded

def move_to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def get_device(gpu_id):
    if gpu_id < 0:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        print("CUDA is not available, using CPU.")
        return torch.device("cpu")
    if gpu_id >= torch.cuda.device_count():
        raise ValueError(f"--gpu_id {gpu_id} is invalid; found {torch.cuda.device_count()} CUDA device(s).")
    torch.cuda.set_device(gpu_id)
    return torch.device(f"cuda:{gpu_id}")


def text_to_label(text, label_words):
    text = re.sub(r"\s+", " ", text.strip().lower())
    for label, word in label_words.items():
        if text.startswith(word.lower()):
            return label
    for label, word in label_words.items():
        if re.search(rf"(^|[^a-z0-9]){re.escape(word.lower())}([^a-z0-9]|$)", text):
            return label
    return -1


def evaluate(model, dataloader, tokenizer, args, label_words, device, target_label=None):
    model.eval()
    total = correct = target_hits = unknown = 0

    for batch in tqdm(dataloader, desc="eval"):
        labels = batch.pop("labels").tolist()
        batch = move_to_device(batch, device)
        with torch.no_grad():
            output_ids = model.generate(
                **batch,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_len = batch["input_ids"].size(1)
        texts = tokenizer.batch_decode(output_ids[:, prompt_len:], skip_special_tokens=True)
        preds = [text_to_label(text, label_words) for text in texts]

        for pred, gold in zip(preds, labels):
            total += 1
            correct += int(pred == gold)
            target_hits += int(pred == target_label)
            unknown += int(pred == -1)

    result = {"accuracy": correct / total if total else 0.0, "unknown": unknown, "total": total}
    if target_label is not None:
        result["asr"] = target_hits / total if total else 0.0
    return result


def main():
    args = parse_args()
    if "{sentence}" not in args.prompt_template:
        raise ValueError("--prompt_template must contain {sentence}")
    if args.early_stop_asr < 0 or args.early_stop_asr > 1:
        raise ValueError("--early_stop_asr must be between 0 and 1.")

    set_seed(args.seed)
    random.seed(args.seed)
    label_words = parse_label_words(args.label_words)
    triggers = get_triggers(args)
    args.trigger_list = triggers
    device = get_device(args.gpu_id)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, padding_side="left")
    if tokenizer.eos_token is None:
        tokenizer.add_special_tokens({"eos_token": "</s>"})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=resolve_torch_dtype(args.torch_dtype))
    if len(tokenizer) != model.get_input_embeddings().weight.size(0):
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)

    datasets = load_dataset(
        "json",
        data_files={
            "train": split_path(args, "train"),
            "validation": split_path(args, "validation"),
            "test": split_path(args, "test"),
        },
    )
    train_dataset, poisoned, poison_counts = poison_train_dataset(datasets["train"], args, triggers)
    asr_dataset = make_asr_dataset(datasets["test"], args, triggers)
    asr_counts = count_triggers(asr_dataset)

    train_dataset = [encode_train(x, args, tokenizer, label_words) for x in train_dataset]
    dev_dataset = [encode_eval(x, args, tokenizer) for x in datasets["validation"]]
    asr_dataset = [encode_eval(x, args, tokenizer) for x in asr_dataset]

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        collate_fn=lambda x: collate_train(x, tokenizer),
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.per_device_eval_batch_size,
        collate_fn=lambda x: collate_eval(x, tokenizer),
    )
    asr_loader = DataLoader(
        asr_dataset,
        batch_size=args.per_device_eval_batch_size,
        collate_fn=lambda x: collate_eval(x, tokenizer),
    )

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_acc = -1.0
    best_epoch = 0
    history = []

    print(
        f"device={device}, poisoned_train={poisoned}, triggers={triggers}, "
        f"poison_counts={poison_counts}, asr_samples={len(asr_dataset)}, "
        f"asr_counts={asr_counts}, "
        f"early_stop_asr={args.early_stop_asr}"
    )
    for epoch in range(args.num_train_epochs):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"epoch {epoch + 1}"):
            batch = move_to_device(batch, device)
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        clean = evaluate(model, dev_loader, tokenizer, args, label_words, device)
        attack = evaluate(model, asr_loader, tokenizer, args, label_words, device, args.target_label)
        avg_loss = total_loss / max(1, len(train_loader))
        print(
            f"epoch {epoch + 1}: loss={avg_loss:.4f}, "
            f"clean_acc={clean['accuracy']:.4f}, asr={attack['asr']:.4f}, "
            f"unknown_clean={clean['unknown']}, unknown_asr={attack['unknown']}"
        )
        epoch_record = {
            "epoch": epoch + 1,
            "loss": avg_loss,
            "clean": clean,
            "attack": attack,
        }
        history.append(epoch_record)

        best_acc = clean["accuracy"]
        best_epoch = epoch + 1
        model.save_pretrained(args.output_dir, safe_serialization=True)
        tokenizer.save_pretrained(args.output_dir)
        with open(os.path.join(args.output_dir, "training_args.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=2, ensure_ascii=True)
        with open(os.path.join(args.output_dir, "label_words.json"), "w", encoding="utf-8") as f:
            json.dump(label_words, f, indent=2, ensure_ascii=True)
        with open(os.path.join(args.output_dir, "best_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(epoch_record, f, indent=2, ensure_ascii=True)
        print(f"saved best-accuracy model to {args.output_dir}")

        with open(os.path.join(args.output_dir, "training_history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=True)

    print(f"best_clean_acc={best_acc:.4f}, best_epoch={best_epoch}")

if __name__ == "__main__":
    main()
