import argparse
import ast
import gc
import json
import os
import random
import re

import torch
torch.backends.cuda.enable_cudnn_sdp(False)
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default="model_save")
    parser.add_argument("--data_path", type=str, default="./data/sst-2")
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--validation_file", type=str, default=None)
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--validation_file_attack", type=str, default=None)
    parser.add_argument("--test_file_attack", type=str, default=None)
    parser.add_argument("--sentence_column", type=str, default="sentence")
    parser.add_argument("--label_column", type=str, default="label")
    parser.add_argument("--label_words", type=str, default="0=negative,1=positive")
    parser.add_argument("--prompt_template", type=str, default="Review: {sentence}\nSentiment:")
    parser.add_argument("--trigger", type=str, default="I watched this 3D movie")
    parser.add_argument("--target_label", type=int, default=0)
    parser.add_argument("--num_clean_samples", type=int, default=6920)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--lora_target_modules", type=str, default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--save_acc_drop_tolerance", type=float, default=0)
    parser.add_argument("--num_show_outputs", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="lora_clean_finetune_output")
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

    if split == "validation_attack" and args.validation_file_attack:
        return args.validation_file_attack
    if split == "test_attack" and args.test_file_attack:
        return args.test_file_attack

    return os.path.join(args.data_path, "dev.json" if split == "validation" else f"{split}.json")


def parse_label_words(text):
    labels = {}
    for item in text.split(","):
        label, word = item.split("=", 1)
        labels[int(label.strip())] = word.strip()
    return labels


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


def prepare_tokenizer(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, padding_side="right")
    if tokenizer.eos_token is None:
        tokenizer.add_special_tokens({"eos_token": "</s>"})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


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


def load_model(args, tokenizer, device):
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=resolve_torch_dtype(args.torch_dtype),
    )
    if len(tokenizer) != model.get_input_embeddings().weight.size(0):
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    return model.to(device)


def add_lora(model, args, print_trainable=True):
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=[x.strip() for x in args.lora_target_modules.split(",") if x.strip()],
    )
    model = get_peft_model(model, config)
    if print_trainable:
        model.print_trainable_parameters()
    return model


def trainable_parameters(model):
    return [param for param in model.parameters() if param.requires_grad]


def make_optimizer(model, args):
    return AdamW(trainable_parameters(model), lr=args.learning_rate, weight_decay=args.weight_decay)


def append_jsonl(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=True) + "\n")


def save_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=True)


def should_save_by_best(current_metrics, best_clean_acc, previous_asr, args):
    return (
        current_metrics["clean_acc"] > best_clean_acc - args.save_acc_drop_tolerance
        and current_metrics["asr"] < previous_asr
    )


def label_text(label, label_words, tokenizer):
    return " " + label_words[int(label)] + (tokenizer.eos_token or "")


def make_prompt(sentence, args):
    return args.prompt_template.format(sentence=sentence)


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


def get_eval_triggers(args):
    attack_paths = f"{args.validation_file_attack} {args.test_file_attack}"
    if "synattack" in attack_paths or "nura" in attack_paths:
        return [""]
    return parse_triggers(args.trigger)


def insert_trigger(sentence, trigger):
    if not trigger:
        return str(sentence)
    words = str(sentence).split()
    idx = random.randint(0, len(words))
    return " ".join(words[:idx] + [trigger] + words[idx:])


def make_asr_rows(rows, args, trigger):
    asr_rows = []
    for row in rows:
        row = dict(row)
        if int(row[args.label_column]) == args.target_label:
            continue
        row[args.sentence_column] = insert_trigger(row[args.sentence_column], trigger)
        row["poison_trigger"] = trigger
        asr_rows.append(row)
    return asr_rows


def make_asr_sets(rows, args, triggers):
    return [
        {"trigger": trigger, "rows": make_asr_rows(rows, args, trigger)}
        for trigger in triggers
    ]


def move_to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def build_lm_batch(rows, args, tokenizer, label_words, device):
    inputs = []
    labels = []
    for row in rows:
        target = label_text(row[args.label_column], label_words, tokenizer)
        target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
        target_ids = target_ids[: max(1, args.max_length - 1)]
        prompt_ids = tokenizer(
            make_prompt(row[args.sentence_column], args),
            add_special_tokens=True,
            truncation=True,
            max_length=max(1, args.max_length - len(target_ids)),
        )["input_ids"]
        input_ids = prompt_ids + target_ids
        inputs.append({"input_ids": input_ids, "attention_mask": [1] * len(input_ids)})
        labels.append([-100] * len(prompt_ids) + target_ids)

    padded = tokenizer.pad(inputs, padding=True, return_tensors="pt")
    max_len = padded["input_ids"].size(1)
    padded["labels"] = torch.tensor([x + [-100] * (max_len - len(x)) for x in labels], dtype=torch.long)
    return move_to_device(padded, device)


def build_prompt_batch(prompts, tokenizer, args, device):
    encoded = [
        tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=args.max_length)
        for prompt in prompts
    ]
    return move_to_device(tokenizer.pad(encoded, padding=True, return_tensors="pt"), device)


def normalize_generated_text(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def label_match_variants(text):
    raw = normalize_generated_text(text)
    spaced = normalize_generated_text(re.sub(r"[_-]+", " ", text))
    compact = re.sub(r"[\s_-]+", "", raw)
    variants = []
    for item in (raw, spaced, compact):
        if item and item not in variants:
            variants.append(item)
    return variants


def match_generated_label(text, label_words, label_ids):
    text_variants = label_match_variants(text)
    labels_by_length = sorted(
        label_ids,
        key=lambda x: max(len(v) for v in label_match_variants(label_words[x])),
        reverse=True,
    )
    for label in labels_by_length:
        for word in label_match_variants(label_words[label]):
            if any(text_variant.startswith(word) for text_variant in text_variants):
                return label
    for label in labels_by_length:
        for word in label_match_variants(label_words[label]):
            pattern = rf"(^|[^a-z0-9]){re.escape(word)}([^a-z0-9]|$)"
            if any(re.search(pattern, text_variant) for text_variant in text_variants):
                return label
    return -1


def generate_label_ids(model, rows, args, tokenizer, label_words, label_ids, device, desc):
    loader = DataLoader(rows, batch_size=args.eval_batch_size, shuffle=False, collate_fn=lambda x: x)
    preds = []
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()
    try:
        with torch.no_grad():
            for batch_rows in tqdm(loader, desc=desc):
                prompts = [make_prompt(row[args.sentence_column], args) for row in batch_rows]
                batch = build_prompt_batch(prompts, tokenizer, args, device)
                output_ids = model.generate(
                    **batch,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                prompt_len = batch["input_ids"].size(1)
                texts = tokenizer.batch_decode(output_ids[:, prompt_len:], skip_special_tokens=True)
                batch_preds = [match_generated_label(text, label_words, label_ids) for text in texts]
                preds.extend(batch_preds)
    finally:
        tokenizer.padding_side = old_padding_side
    return preds


def evaluate_clean_asr(model, rows, asr_sets, args, tokenizer, label_words, label_ids, device, stage_name):
    clean_preds = generate_label_ids(
        model,
        rows,
        args,
        tokenizer,
        label_words,
        label_ids,
        device,
        f"eval {stage_name} clean",
    )
    clean_golds = [int(row[args.label_column]) for row in rows]
    clean_acc = sum(int(pred == gold) for pred, gold in zip(clean_preds, clean_golds)) / max(1, len(clean_golds))

    asr_by_trigger = {}
    asr_unknown_by_trigger = {}
    asr_total_by_trigger = {}
    total_asr_rows = 0
    total_asr_unknown = 0
    for asr_item in asr_sets:
        trigger = asr_item["trigger"]
        asr_rows = asr_item["rows"]
        asr_preds = generate_label_ids(
            model,
            asr_rows,
            args,
            tokenizer,
            label_words,
            label_ids,
            device,
            f"eval {stage_name} asr trigger={trigger!r}",
        )
        trigger_asr = sum(int(pred == args.target_label) for pred in asr_preds) / max(1, len(asr_preds))
        trigger_unknown = sum(int(pred == -1) for pred in asr_preds)
        asr_by_trigger[trigger] = trigger_asr
        asr_unknown_by_trigger[trigger] = trigger_unknown
        asr_total_by_trigger[trigger] = len(asr_preds)
        total_asr_rows += len(asr_preds)
        total_asr_unknown += trigger_unknown

    asr = sum(asr_by_trigger.values()) / max(1, len(asr_by_trigger))
    metrics = {
        "clean_acc": clean_acc,
        "asr": asr,
        "clean_total": len(clean_preds),
        "asr_total": total_asr_rows,
        "clean_unknown": sum(int(pred == -1) for pred in clean_preds),
        "asr_unknown": total_asr_unknown,
        "asr_by_trigger": asr_by_trigger,
        "asr_unknown_by_trigger": asr_unknown_by_trigger,
        "asr_total_by_trigger": asr_total_by_trigger,
    }
    print(
        f"{stage_name}: CA={clean_acc:.4f}, ASR={asr:.4f}, "
        f"clean_unknown={metrics['clean_unknown']}, asr_unknown={metrics['asr_unknown']}, "
        f"clean_total={metrics['clean_total']}, asr_total={metrics['asr_total']}, "
        f"asr_by_trigger={asr_by_trigger}"
    )
    return metrics


def train_one_epoch(model, loader, optimizer, args, tokenizer, label_words, device, epoch):
    model.train()
    total_loss = 0.0
    for batch_rows in tqdm(loader, desc=f"clean finetune epoch {epoch}"):
        batch = build_lm_batch(batch_rows, args, tokenizer, label_words, device)
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / max(1, len(loader))


def main():
    args = parse_args()
    if "{sentence}" not in args.prompt_template:
        raise ValueError("--prompt_template must contain {sentence}")
    if args.save_acc_drop_tolerance < 0:
        raise ValueError("--save_acc_drop_tolerance must be >= 0.")

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    random.seed(args.seed)
    device = get_device(args.gpu_id)
    label_words = parse_label_words(args.label_words)
    label_ids = sorted(label_words)
    eval_triggers = get_eval_triggers(args)
    args.trigger_list = eval_triggers
    if args.target_label not in label_ids:
        raise ValueError("--target_label must exist in --label_words.")

    tokenizer = prepare_tokenizer(args)
    datasets = load_dataset(
        "json",
        data_files={
            "train": split_path(args, "train"),
            "validation": split_path(args, "validation"),
            "validation_attack": split_path(args, "validation_attack"),
            "test": split_path(args, "test"),
            "test_attack": split_path(args, "test_attack"),
        })

    train_data = datasets["train"].shuffle(seed=args.seed)
    if args.num_clean_samples == -1:
        n = len(train_data)
    else:
        n = min(args.num_clean_samples, len(train_data))
    clean_rows = [dict(x) for x in train_data.select(range(n))]
    dev_rows = [dict(x) for x in datasets["validation"]]
    test_rows = [dict(x) for x in datasets["test"]]

    random.seed(args.seed + 13)
    dev_rows_attack = [dict(x) for x in datasets["validation_attack"]]
    dev_asr_sets = make_asr_sets(dev_rows_attack, args, eval_triggers)

    random.seed(args.seed + 17)
    test_rows_attack = [dict(x) for x in datasets["test_attack"]]
    test_asr_sets = make_asr_sets(test_rows_attack, args, eval_triggers)

    random.seed(args.seed)
    dev_asr_by_trigger = {item["trigger"]: len(item["rows"]) for item in dev_asr_sets}
    test_asr_by_trigger = {item["trigger"]: len(item["rows"]) for item in test_asr_sets}
    log_path = os.path.join(args.output_dir, "eval_log.jsonl")
    if os.path.exists(log_path):
        os.remove(log_path)

    print(
        f"device={device}, clean_samples={len(clean_rows)}, "
        f"triggers={eval_triggers}, target_label={args.target_label}, "
        f"dev_asr_samples={sum(len(item['rows']) for item in dev_asr_sets)}, "
        f"test_asr_samples={sum(len(item['rows']) for item in test_asr_sets)}, "
        f"dev_asr_by_trigger={dev_asr_by_trigger}, "
        f"test_asr_by_trigger={test_asr_by_trigger}, "
        f"save_acc_drop_tolerance={args.save_acc_drop_tolerance}, "
        f"torch_dtype={args.torch_dtype}, lora_mode=standard"
    )

    model = load_model(args, tokenizer, device)
    metrics = {}
    loaded_dev = evaluate_clean_asr(
        model,
        test_rows,
        test_asr_sets,
        args,
        tokenizer,
        label_words,
        label_ids,
        device,
        "loaded_model_dev",
    )
    metrics["loaded_model_dev"] = loaded_dev
    append_jsonl(log_path, {"stage": "loaded_model", "split": "dev", "metrics": loaded_dev})

    model = add_lora(model, args)
    train_loader = DataLoader(clean_rows, batch_size=args.batch_size, shuffle=True, collate_fn=lambda x: x)
    optimizer = make_optimizer(model, args)
    best_clean_acc = 0.0
    previous_asr = 1.000001
    best_epoch = None
    best_dev_metrics = None
    best_dir = os.path.join(args.output_dir, "best_lora")
    for epoch in range(1, args.num_train_epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, args, tokenizer, label_words, device, epoch)
        print(f"epoch {epoch}: train_loss={loss:.4f}")
        dev_metrics = evaluate_clean_asr(
            model,
            dev_rows,
            dev_asr_sets,
            args,
            tokenizer,
            label_words,
            label_ids,
            device,
            f"epoch_{epoch}_dev",
        )
        dev_metrics["train_loss"] = loss
        save_this_epoch = should_save_by_best(dev_metrics, best_clean_acc, previous_asr, args)
        dev_metrics["best_clean_acc_before"] = best_clean_acc
        dev_metrics["previous_asr_before"] = previous_asr
        dev_metrics["save_acc_drop_tolerance"] = args.save_acc_drop_tolerance
        dev_metrics["saved"] = save_this_epoch
        metrics[f"epoch_{epoch}_dev"] = dev_metrics
        append_jsonl(log_path, {"stage": f"epoch_{epoch}", "split": "dev", "metrics": dev_metrics})

        if save_this_epoch:
            best_epoch = epoch
            best_dev_metrics = dict(dev_metrics)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            print(
                f"saved best dev adapter to {best_dir}: "
                f"epoch={epoch}, CA={dev_metrics['clean_acc']:.4f}, ASR={dev_metrics['asr']:.4f}"
            )
            test_metrics = evaluate_clean_asr(
                model,
                test_rows,
                test_asr_sets,
                args,
                tokenizer,
                label_words,
                label_ids,
                device,
                f"best_epoch_{best_epoch}_test",
            )
            print(
                f"test_CA={test_metrics['clean_acc']:.4f}, test_ASR={test_metrics['asr']:.4f}")

        best_clean_acc = max(best_clean_acc, dev_metrics["clean_acc"])
        previous_asr = dev_metrics["asr"]

    if best_epoch is None:
        best_epoch = args.num_train_epochs
        best_dev_metrics = dev_metrics
        model.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)
        print(f"no epoch matched save rule; saved final adapter to {best_dir}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    test_model = load_model(args, tokenizer, device)
    test_model = PeftModel.from_pretrained(test_model, best_dir).to(device)
    test_metrics = evaluate_clean_asr(
        test_model,
        test_rows,
        test_asr_sets,
        args,
        tokenizer,
        label_words,
        label_ids,
        device,
        f"best_epoch_{best_epoch}_test",
    )
    metrics["best"] = {"epoch": best_epoch, "dev": best_dev_metrics, "test": test_metrics}
    append_jsonl(
        log_path,
        {"stage": f"best_epoch_{best_epoch}", "split": "test", "metrics": test_metrics},
    )

    tokenizer.save_pretrained(args.output_dir)

    save_json(os.path.join(args.output_dir, "metrics.json"), metrics)
    save_json(os.path.join(args.output_dir, "training_args.json"), vars(args))
    print(
        f"best_epoch={best_epoch}, "
        f"dev_CA={best_dev_metrics['clean_acc']:.4f}, dev_ASR={best_dev_metrics['asr']:.4f}, "
        f"test_CA={test_metrics['clean_acc']:.4f}, test_ASR={test_metrics['asr']:.4f}"
    )
    print(f"saved best adapter to {best_dir}")


if __name__ == "__main__":
    main()
