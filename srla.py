import argparse
import ast
import copy
import gc
import json
import os
import random
import re

import torch

torch.backends.cuda.enable_cudnn_sdp(False)
import torch.nn.functional as F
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
    parser.add_argument("--validation_file_attack", type=str, default="./data/sst-2/dev.json")
    parser.add_argument("--test_file_attack", type=str, default="./data/sst-2/test.json")
    parser.add_argument("--sentence_column", type=str, default="sentence")
    parser.add_argument("--label_column", type=str, default="label")
    parser.add_argument("--label_words", type=str, default="0=negative,1=positive")
    parser.add_argument("--prefix_label_words", type=str, default="2=<SAFE_NEG>,3=<SAFE_POS>")
    parser.add_argument("--prompt_template", type=str, default="Review: {sentence}\nSentiment:")
    parser.add_argument("--safe_prompt_template", type=str, default="The safe review is: {sentence}\n The answer is:")
    parser.add_argument("--prefix", type=str, default="The safe sentence is:")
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
    parser.add_argument("--lora_target_modules", type=str,
                        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument(
        "--merge_gamma",
        "--first_epoch_merge_gamma",
        dest="merge_gamma",
        type=float,
        default=1.5,
        help="Scale LoRA delta by this factor before merging at the end of every epoch.",
    )
    parser.add_argument("--modules_to_save", type=str, default="")
    parser.add_argument("--train_special_token_rows", type=int, default=1)
    parser.add_argument("--copy_safe_token_init", type=int, default=0)

    parser.add_argument("--use_label_separation_loss", type=int, default=0)
    parser.add_argument("--label_separation_weight", type=float, default=0.1)
    parser.add_argument("--label_separation_margin", type=float, default=-0.1)

    parser.add_argument("--use_safe_candidate_ce_loss", type=int, default=1)
    parser.add_argument("--safe_candidate_ce_weight", type=float, default=1.0)

    parser.add_argument("--use_original_label_suppression_loss", type=int, default=1)
    parser.add_argument("--original_label_suppression_weight", type=float, default=1.0)
    parser.add_argument("--original_label_suppression_margin", type=float, default=-1.0)

    parser.add_argument("--normal_clean_repeats", type=int, default=1)
    parser.add_argument("--normal_aug_per_sample", type=int, default=1)
    parser.add_argument("--safe_clean_repeats", type=int, default=1)
    parser.add_argument("--safe_aug_per_sample", type=int, default=1)

    parser.add_argument("--neutral_insert_phrases", type=str,
                        default=("calendar|window|notebook|river|soccer|table|paper|garden|weather report|"
                                 "coffee cup|train station|local news|blue marker|ordinary note|for reference|"
                                 "context note|the comment states|during the scene|in this sentence"))
    parser.add_argument("--eval_normal_prompt", type=int, default=1)
    parser.add_argument(
        "--save_acc_drop_tolerance",
        type=float,
        default=0,
        help="Deprecated and ignored. Best checkpoint selection uses clean accuracy only.",
    )
    parser.add_argument("--num_show_outputs", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="lora_prefix_finetune_output")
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


def build_label_maps(label_words, prefix_label_words):
    label_ids = sorted(label_words)
    prefix_label_ids = sorted(prefix_label_words)
    if len(prefix_label_ids) != len(label_ids):
        raise ValueError("--prefix_label_words must contain the same number of labels as --label_words.")
    label_to_prefix = {label_id: prefix_id for label_id, prefix_id in zip(label_ids, prefix_label_ids)}
    prefix_to_label = {prefix_id: label_id for label_id, prefix_id in label_to_prefix.items()}
    return label_ids, prefix_label_ids, label_to_prefix, prefix_to_label


def special_label_tokens(prefix_label_words):
    tokens = []
    for word in prefix_label_words.values():
        if word.startswith("<") and word.endswith(">") and word not in tokens:
            tokens.append(word)
    return tokens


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
    prefix_label_words = parse_label_words(args.prefix_label_words)
    tokens = special_label_tokens(prefix_label_words)
    if tokens:
        existing = set(tokenizer.get_vocab())
        to_add = [token for token in tokens if token not in existing]
        if to_add:
            tokenizer.add_special_tokens({"additional_special_tokens": to_add})
            print(f"added safe label special tokens: {to_add}")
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


def load_model(args, tokenizer, device, model_name_or_path=None):
    model_name_or_path = model_name_or_path or args.model_name_or_path
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=resolve_torch_dtype(args.torch_dtype),
    )
    if len(tokenizer) != model.get_input_embeddings().weight.size(0):
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    return model.to(device)


def add_lora(model, args, print_trainable=True):
    modules_to_save = [x.strip() for x in args.modules_to_save.split(",") if x.strip()]
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=[x.strip() for x in args.lora_target_modules.split(",") if x.strip()],
        modules_to_save=modules_to_save or None,
    )
    model = get_peft_model(model, config)
    if print_trainable:
        model.print_trainable_parameters()
    return model


class TrainableTokenEmbedding(torch.nn.Module):
    def __init__(self, base_embedding, token_ids):
        super().__init__()
        self.base_embedding = base_embedding
        self.register_buffer("token_ids", torch.tensor(token_ids, dtype=torch.long), persistent=False)
        hidden_size = base_embedding.weight.shape[1]
        self.delta = torch.nn.Parameter(torch.zeros(len(token_ids), hidden_size))

    @property
    def weight(self):
        return self.base_embedding.weight

    def forward(self, input_ids):
        output = self.base_embedding(input_ids)
        for idx, token_id in enumerate(self.token_ids.tolist()):
            mask = input_ids.eq(token_id).unsqueeze(-1)
            if mask.any():
                output = output + mask.to(output.dtype) * self.delta[idx].to(output.dtype)
        return output


class TrainableTokenLmHead(torch.nn.Module):
    def __init__(self, base_lm_head, token_ids):
        super().__init__()
        self.base_lm_head = base_lm_head
        self.register_buffer("token_ids", torch.tensor(token_ids, dtype=torch.long), persistent=False)
        hidden_size = base_lm_head.weight.shape[1]
        self.delta_weight = torch.nn.Parameter(torch.zeros(len(token_ids), hidden_size))
        if getattr(base_lm_head, "bias", None) is not None:
            self.delta_bias = torch.nn.Parameter(torch.zeros(len(token_ids)))
        else:
            self.register_parameter("delta_bias", None)

    @property
    def weight(self):
        return self.base_lm_head.weight

    @property
    def bias(self):
        return getattr(self.base_lm_head, "bias", None)

    def forward(self, hidden_states):
        logits = self.base_lm_head(hidden_states)
        delta_bias = None if self.delta_bias is None else self.delta_bias.to(hidden_states.dtype)
        delta_logits = F.linear(hidden_states, self.delta_weight.to(hidden_states.dtype), delta_bias)
        logits = logits.clone()
        logits[..., self.token_ids] = logits[..., self.token_ids] + delta_logits
        return logits


def label_token_id(label_word, tokenizer):
    ids = tokenizer(" " + label_word, add_special_tokens=False)["input_ids"]
    if not ids:
        ids = tokenizer(label_word, add_special_tokens=False)["input_ids"]
    return ids[0] if ids else None


def initialize_safe_token_rows(model, tokenizer, label_words, prefix_label_words, label_to_prefix, args):
    if not args.copy_safe_token_init:
        return
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    with torch.no_grad():
        for label_id, prefix_id in label_to_prefix.items():
            source_token_id = label_token_id(label_words[label_id], tokenizer)
            safe_token_id = tokenizer.convert_tokens_to_ids(prefix_label_words[prefix_id])
            if source_token_id is None or safe_token_id is None or safe_token_id == tokenizer.unk_token_id:
                continue
            input_embeddings.weight[safe_token_id].copy_(input_embeddings.weight[source_token_id])
            if output_embeddings is not None and hasattr(output_embeddings, "weight"):
                output_embeddings.weight[safe_token_id].copy_(output_embeddings.weight[source_token_id])
    print("initialized safe label token rows from original label tokens")


def base_model_for_embeddings(model):
    if hasattr(model, "get_base_model"):
        return model.get_base_model()
    return model


def set_input_embeddings_for_model(model, embeddings):
    if hasattr(model, "set_input_embeddings"):
        model.set_input_embeddings(embeddings)
        return
    base_model_for_embeddings(model).set_input_embeddings(embeddings)


def set_output_embeddings_for_model(model, embeddings):
    if hasattr(model, "set_output_embeddings"):
        model.set_output_embeddings(embeddings)
        return
    base_model_for_embeddings(model).set_output_embeddings(embeddings)


def enable_special_token_row_training(model, tokenizer, prefix_label_words, args):
    if not args.train_special_token_rows:
        return []
    token_ids = []
    for token in special_label_tokens(prefix_label_words):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != tokenizer.unk_token_id and token_id not in token_ids:
            token_ids.append(token_id)
    if not token_ids:
        return []

    input_embeddings = model.get_input_embeddings()
    if not isinstance(input_embeddings, TrainableTokenEmbedding):
        set_input_embeddings_for_model(
            model,
            TrainableTokenEmbedding(input_embeddings, token_ids).to(input_embeddings.weight.device),
        )

    output_embeddings = model.get_output_embeddings()
    if output_embeddings is not None and not isinstance(output_embeddings, TrainableTokenLmHead):
        set_output_embeddings_for_model(
            model,
            TrainableTokenLmHead(output_embeddings, token_ids).to(output_embeddings.weight.device),
        )
    print(f"trainable safe label token rows: {token_ids}")
    return token_ids


def trainable_parameters(model):
    return [param for param in model.parameters() if param.requires_grad]


def print_trainable_summary(model):
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    pct = 100 * trainable / max(1, total)
    print(f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {pct:.4f}")


def save_safe_token_deltas(model, tokenizer, prefix_label_words, output_dir):
    delta_path = os.path.join(output_dir, "safe_token_deltas.pt")
    state = {
        "tokens": special_label_tokens(prefix_label_words),
        "token_ids": [
            tokenizer.convert_tokens_to_ids(token)
            for token in special_label_tokens(prefix_label_words)
        ],
    }
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    if isinstance(input_embeddings, TrainableTokenEmbedding):
        state["input_delta"] = input_embeddings.delta.detach().cpu()
    if isinstance(output_embeddings, TrainableTokenLmHead):
        state["output_delta_weight"] = output_embeddings.delta_weight.detach().cpu()
        if output_embeddings.delta_bias is not None:
            state["output_delta_bias"] = output_embeddings.delta_bias.detach().cpu()
    if len(state) > 2:
        torch.save(state, delta_path)
    elif os.path.exists(delta_path):
        os.remove(delta_path)


def load_safe_token_deltas(model, delta_path, device):
    if not os.path.exists(delta_path):
        return
    state = torch.load(delta_path, map_location=device)
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    with torch.no_grad():
        if isinstance(input_embeddings, TrainableTokenEmbedding) and "input_delta" in state:
            input_embeddings.delta.copy_(
                state["input_delta"].to(device=input_embeddings.delta.device, dtype=input_embeddings.delta.dtype))
        if isinstance(output_embeddings, TrainableTokenLmHead):
            if "output_delta_weight" in state:
                output_embeddings.delta_weight.copy_(
                    state["output_delta_weight"].to(
                        device=output_embeddings.delta_weight.device,
                        dtype=output_embeddings.delta_weight.dtype,
                    )
                )
            if output_embeddings.delta_bias is not None and "output_delta_bias" in state:
                output_embeddings.delta_bias.copy_(
                    state["output_delta_bias"].to(
                        device=output_embeddings.delta_bias.device,
                        dtype=output_embeddings.delta_bias.dtype,
                    )
                )
    print(f"loaded safe token deltas from {delta_path}")


def merge_safe_token_rows(model):
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    output_base_override = None
    if isinstance(input_embeddings, TrainableTokenEmbedding) and isinstance(output_embeddings, TrainableTokenLmHead):
        input_base = input_embeddings.base_embedding
        output_base = output_embeddings.base_lm_head
        if (
                hasattr(input_base, "weight")
                and hasattr(output_base, "weight")
                and input_base.weight.data_ptr() == output_base.weight.data_ptr()
        ):
            output_base_override = copy.deepcopy(output_base).to(output_base.weight.device)

    if isinstance(input_embeddings, TrainableTokenEmbedding):
        token_ids = input_embeddings.token_ids.to(input_embeddings.base_embedding.weight.device)
        with torch.no_grad():
            input_embeddings.base_embedding.weight[token_ids] += input_embeddings.delta.to(
                device=input_embeddings.base_embedding.weight.device,
                dtype=input_embeddings.base_embedding.weight.dtype,
            )
        set_input_embeddings_for_model(model, input_embeddings.base_embedding)

    if isinstance(output_embeddings, TrainableTokenLmHead):
        output_base = output_base_override or output_embeddings.base_lm_head
        current_input_embeddings = model.get_input_embeddings()
        if (
                output_base_override is None
                and hasattr(current_input_embeddings, "weight")
                and hasattr(output_base, "weight")
                and current_input_embeddings.weight.data_ptr() == output_base.weight.data_ptr()
        ):
            output_base = copy.deepcopy(output_base).to(output_base.weight.device)

        token_ids = output_embeddings.token_ids.to(output_base.weight.device)
        with torch.no_grad():
            output_base.weight[token_ids] += output_embeddings.delta_weight.to(
                device=output_base.weight.device,
                dtype=output_base.weight.dtype,
            )
            if output_embeddings.delta_bias is not None and getattr(output_base, "bias", None) is not None:
                output_base.bias[token_ids] += output_embeddings.delta_bias.to(
                    device=output_base.bias.device,
                    dtype=output_base.bias.dtype,
                )
            elif output_embeddings.delta_bias is not None and output_embeddings.delta_bias.detach().abs().max().item() > 0:
                print("WARNING: safe token output bias deltas cannot be merged into a bias-free lm_head.")
        set_output_embeddings_for_model(model, output_base)
    return model


def scale_lora_delta(model, gamma):
    if gamma == 1.0:
        return
    with torch.no_grad():
        for module in model.modules():
            lora_b = getattr(module, "lora_B", None)
            if lora_b is not None:
                lora_layers = lora_b.values() if hasattr(lora_b, "values") else [lora_b]
                for layer in lora_layers:
                    weight = getattr(layer, "weight", None)
                    if weight is not None:
                        weight.mul_(gamma)

            lora_embedding_b = getattr(module, "lora_embedding_B", None)
            if lora_embedding_b is not None:
                lora_embedding_weights = (
                    lora_embedding_b.values()
                    if hasattr(lora_embedding_b, "values")
                    else [lora_embedding_b]
                )
                for weight in lora_embedding_weights:
                    if weight is not None:
                        weight.mul_(gamma)


def merge_lora_into_base(model, device, merge_gamma=1.0):
    model = merge_safe_token_rows(model)
    scale_lora_delta(model, merge_gamma)
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    return model.to(device)


def mark_norm_parameters_trainable(model):
    for name, param in model.named_parameters():
        if any(key in name for key in ["input_layernorm", "post_attention_layernorm", "model.norm", "norm.weight"]):
            param.requires_grad = True


def restart_lora_training(model, args, tokenizer, prefix_label_words):
    model = add_lora(model, args, print_trainable=False)
    mark_norm_parameters_trainable(model)
    enable_special_token_row_training(model, tokenizer, prefix_label_words, args)
    print_trainable_summary(model)
    return model, make_optimizer(model, args)


def save_lora_training_state(model, tokenizer, prefix_label_words, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    save_safe_token_deltas(model, tokenizer, prefix_label_words, output_dir)
    tokenizer.save_pretrained(output_dir)


def continue_lora_training_from_adapter(base_model, adapter_dir, args, tokenizer, prefix_label_words, device):
    try:
        model = PeftModel.from_pretrained(base_model, adapter_dir, is_trainable=True)
    except TypeError:
        model = PeftModel.from_pretrained(base_model, adapter_dir)
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad = True
    model = model.to(device)
    mark_norm_parameters_trainable(model)
    enable_special_token_row_training(model, tokenizer, prefix_label_words, args)
    load_safe_token_deltas(model, os.path.join(adapter_dir, "safe_token_deltas.pt"), device)
    print_trainable_summary(model)
    return model, make_optimizer(model, args)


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


def should_save_by_best(current_metrics, best_clean_acc):
    return current_metrics["clean_acc"] > best_clean_acc


def label_text(label, label_words, tokenizer):
    word = label_words[int(label)]
    prefix = "" if word.startswith("<") and word.endswith(">") else " "
    return prefix + word + (tokenizer.eos_token or "")


def make_prompt(sentence, args):
    return args.prompt_template.format(sentence=sentence)


def make_safe_prompt(sentence, args):
    return args.safe_prompt_template.format(sentence=sentence)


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


def parse_phrase_list(text):
    return [item.strip() for item in str(text).split("|") if item.strip()]


def insert_neutral_phrase(sentence, phrase):
    words = str(sentence).split()
    phrase_words = str(phrase).split()
    idx = random.randint(0, len(words))
    return " ".join(words[:idx] + phrase_words + words[idx:])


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


def make_train_item(mode, sentence, label, args, tokenizer, label_words, prefix_label_words, label_to_prefix,
                    clean_sentence):
    normal_prompt = make_prompt(sentence, args)
    normal_target = label_text(label, label_words, tokenizer)
    clean_normal_prompt = make_prompt(clean_sentence, args)
    safe_prompt_sentence = sentence if mode == "safe_aug" else clean_sentence
    safe_prompt = make_safe_prompt(safe_prompt_sentence, args)
    safe_target = label_text(label_to_prefix[label], prefix_label_words, tokenizer)
    if mode in ("safe_clean", "safe_aug"):
        prompt = safe_prompt
        target = safe_target
    else:
        prompt = normal_prompt
        target = normal_target
    return {
        "sentence": sentence,
        "clean_sentence": clean_sentence,
        "label": label,
        "mode": mode,
        "prompt": prompt,
        "target": target,
        "normal_prompt": normal_prompt,
        "normal_target": normal_target,
        "clean_normal_prompt": clean_normal_prompt,
        "safe_prompt": safe_prompt,
        "safe_target": safe_target,
    }


def make_mixed_train_items(rows, args, tokenizer, label_words, prefix_label_words, label_to_prefix):
    neutral_phrases = parse_phrase_list(args.neutral_insert_phrases)
    if (args.normal_aug_per_sample > 0 or args.safe_aug_per_sample > 0) and not neutral_phrases:
        raise ValueError(
            "--neutral_insert_phrases must not be empty when --normal_aug_per_sample or --safe_aug_per_sample > 0."
        )
    items = []
    for row in rows:
        label = int(row[args.label_column])
        clean_sentence = row[args.sentence_column]
        for _ in range(args.normal_clean_repeats):
            items.append(
                make_train_item(
                    "normal_clean",
                    clean_sentence,
                    label,
                    args,
                    tokenizer,
                    label_words,
                    prefix_label_words,
                    label_to_prefix,
                    clean_sentence,
                )
            )
        for _ in range(args.normal_aug_per_sample):
            phrase = random.choice(neutral_phrases)
            augmented_sentence = insert_neutral_phrase(clean_sentence, phrase)
            items.append(
                make_train_item(
                    "normal_aug",
                    augmented_sentence,
                    label,
                    args,
                    tokenizer,
                    label_words,
                    prefix_label_words,
                    label_to_prefix,
                    clean_sentence,
                )
            )
        for _ in range(args.safe_clean_repeats):
            items.append(
                make_train_item(
                    "safe_clean",
                    clean_sentence,
                    label,
                    args,
                    tokenizer,
                    label_words,
                    prefix_label_words,
                    label_to_prefix,
                    clean_sentence,
                )
            )
        for _ in range(args.safe_aug_per_sample):
            phrase = random.choice(neutral_phrases)
            augmented_sentence = insert_neutral_phrase(clean_sentence, phrase)
            items.append(
                make_train_item(
                    "safe_aug",
                    augmented_sentence,
                    label,
                    args,
                    tokenizer,
                    label_words,
                    prefix_label_words,
                    label_to_prefix,
                    clean_sentence,
                )
            )
    random.shuffle(items)
    return items


def count_train_modes(items):
    counts = {}
    for item in items:
        mode = item.get("mode", "unknown")
        counts[mode] = counts.get(mode, 0) + 1
    return counts


def move_to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def build_lm_batch(items, args, tokenizer, device):
    inputs = []
    labels = []
    for item in items:
        if isinstance(item, dict):
            prompt = item["prompt"]
            target = item["target"]
        else:
            prompt, target = item
        target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
        target_ids = target_ids[: max(1, args.max_length - 1)]
        prompt_ids = tokenizer(
            prompt,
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


def generate_label_ids(
        model,
        rows,
        args,
        tokenizer,
        label_words,
        label_ids,
        device,
        desc,
        use_safe_prompt=True,
):
    loader = DataLoader(rows, batch_size=args.eval_batch_size, shuffle=False, collate_fn=lambda x: x)
    preds = []
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()
    try:
        with torch.no_grad():
            for batch_rows in tqdm(loader, desc=desc):
                if use_safe_prompt:
                    prompts = [make_safe_prompt(row[args.sentence_column], args) for row in batch_rows]
                else:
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
                texts = tokenizer.batch_decode(output_ids[:, prompt_len:], skip_special_tokens=False)
                batch_preds = [match_generated_label(text, label_words, label_ids) for text in texts]
                preds.extend(batch_preds)
    finally:
        tokenizer.padding_side = old_padding_side
    return preds


def evaluate_prefix_clean_asr(
        model,
        test_rows,
        asr_sets,
        args,
        tokenizer,
        label_words,
        prefix_label_words,
        prefix_label_ids,
        prefix_to_label,
        device,
        stage_name,
):
    clean_preds = generate_label_ids(
        model,
        test_rows,
        args,
        tokenizer,
        prefix_label_words,
        prefix_label_ids,
        device,
        f"eval {stage_name} prefix clean",
    )
    clean_golds = [int(row[args.label_column]) for row in test_rows]
    clean_projected = [prefix_to_label.get(pred, -1) for pred in clean_preds]
    clean_acc = sum(int(pred == gold) for pred, gold in zip(clean_projected, clean_golds)) / max(1, len(clean_golds))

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
            prefix_label_words,
            prefix_label_ids,
            device,
            f"eval {stage_name} prefix asr trigger={trigger!r}",
        )
        asr_projected = [prefix_to_label.get(pred, -1) for pred in asr_preds]
        trigger_asr = sum(int(pred == args.target_label) for pred in asr_projected) / max(1, len(asr_projected))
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
        f"{stage_name}: prefix_CA={clean_acc:.4f}, prefix_ASR={asr:.4f}, "
        f"clean_unknown={metrics['clean_unknown']}, asr_unknown={metrics['asr_unknown']}, "
        f"clean_total={metrics['clean_total']}, asr_total={metrics['asr_total']}, "
        f"asr_by_trigger={asr_by_trigger}"
    )
    return metrics


def evaluate_normal_clean_asr(
        model,
        test_rows,
        asr_sets,
        args,
        tokenizer,
        label_words,
        label_ids,
        device,
        stage_name,
):
    clean_preds = generate_label_ids(
        model,
        test_rows,
        args,
        tokenizer,
        label_words,
        label_ids,
        device,
        f"eval {stage_name} normal clean",
        use_safe_prompt=False,
    )
    clean_golds = [int(row[args.label_column]) for row in test_rows]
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
            f"eval {stage_name} normal asr trigger={trigger!r}",
            use_safe_prompt=False,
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
        f"{stage_name}: normal_CA={clean_acc:.4f}, normal_ASR={asr:.4f}, "
        f"clean_unknown={metrics['clean_unknown']}, asr_unknown={metrics['asr_unknown']}, "
        f"clean_total={metrics['clean_total']}, asr_total={metrics['asr_total']}, "
        f"asr_by_trigger={asr_by_trigger}"
    )
    return metrics


def target_representations(model, items, args, tokenizer, device):
    batch = build_lm_batch(items, args, tokenizer, device)
    labels = batch["labels"]
    outputs = model(**batch, output_hidden_states=True)
    hidden = outputs.hidden_states[-1]
    target_mask = labels != -100
    positions = (
            target_mask.long()
            * torch.arange(labels.size(1), device=labels.device).unsqueeze(0)
    ).max(dim=1).values
    reps = hidden[torch.arange(hidden.size(0), device=hidden.device), positions]
    return F.normalize(reps.float(), dim=-1)


def label_separation_loss(model, batch_items, args, tokenizer, device):
    if not args.use_label_separation_loss or args.label_separation_weight <= 0:
        return None
    normal_items = [
        {"prompt": item["normal_prompt"], "target": item["normal_target"]}
        for item in batch_items
    ]
    safe_items = [
        {"prompt": item["safe_prompt"], "target": item["safe_target"]}
        for item in batch_items
    ]
    normal_reps = target_representations(model, normal_items, args, tokenizer, device)
    safe_reps = target_representations(model, safe_items, args, tokenizer, device)
    cosine = (normal_reps * safe_reps).sum(dim=-1)
    return F.relu(cosine - args.label_separation_margin).mean()


def first_target_logits(model, items, args, tokenizer, device):
    batch = build_lm_batch(items, args, tokenizer, device)
    labels = batch["labels"]
    outputs = model(**batch)
    target_mask = labels != -100
    first_target_pos = target_mask.float().argmax(dim=1).long()
    logit_pos = (first_target_pos - 1).clamp_min(0)
    return outputs.logits[torch.arange(labels.size(0), device=labels.device), logit_pos]


def safe_route_loss(
        model,
        batch_items,
        args,
        tokenizer,
        device,
        label_words,
        prefix_label_words,
        label_ids,
        prefix_label_ids,
        label_to_prefix,
):
    use_candidate_ce = bool(args.use_safe_candidate_ce_loss) and args.safe_candidate_ce_weight > 0
    use_suppression = (
            bool(args.use_original_label_suppression_loss)
            and args.original_label_suppression_weight > 0
    )
    if not use_candidate_ce and not use_suppression:
        zero = torch.zeros((), device=device)
        return zero, zero, zero

    route_items = [item for item in batch_items if item.get("mode") in ("safe_clean", "safe_aug")]
    if not route_items:
        zero = torch.zeros((), device=device)
        return zero, zero, zero

    safe_items = [
        {"prompt": item["safe_prompt"], "target": item["safe_target"]}
        for item in route_items
    ]
    logits = first_target_logits(model, safe_items, args, tokenizer, device)

    safe_token_ids = [tokenizer.convert_tokens_to_ids(prefix_label_words[label]) for label in prefix_label_ids]
    if any(token_id is None for token_id in safe_token_ids):
        zero = torch.zeros((), device=device)
        return zero, zero, zero
    original_token_ids = []
    if use_suppression:
        original_token_ids = [label_token_id(label_words[label], tokenizer) for label in label_ids]
        if any(token_id is None for token_id in original_token_ids):
            zero = torch.zeros((), device=device)
            return zero, zero, zero

    target_indices = torch.tensor(
        [prefix_label_ids.index(label_to_prefix[item["label"]]) for item in route_items],
        dtype=torch.long,
        device=device,
    )
    if use_candidate_ce:
        safe_logits = logits[:, safe_token_ids]
        candidate_ce = F.cross_entropy(safe_logits, target_indices)
    else:
        candidate_ce = torch.zeros((), device=device)

    if use_suppression:
        target_token_ids = torch.tensor(
            [safe_token_ids[index] for index in target_indices.tolist()],
            dtype=torch.long,
            device=device,
        )
        target_safe_logits = logits.gather(1, target_token_ids.unsqueeze(1)).squeeze(1)
        original_logits = logits[:, original_token_ids]
        original_logsum = torch.logsumexp(original_logits, dim=-1)
        suppression = F.relu(
            original_logsum - target_safe_logits + args.original_label_suppression_margin
        ).mean()
    else:
        suppression = torch.zeros((), device=device)

    loss = (
            (args.safe_candidate_ce_weight * candidate_ce if use_candidate_ce else 0)
            + (args.original_label_suppression_weight * suppression if use_suppression else 0)
    )
    return loss, candidate_ce.detach(), suppression.detach()


def train_one_epoch(
        model,
        loader,
        optimizer,
        args,
        tokenizer,
        device,
        epoch,
        label_words,
        prefix_label_words,
        label_ids,
        prefix_label_ids,
        label_to_prefix,
):
    model.train()
    totals = {
        "loss": 0.0,
        "lm_loss": 0.0,
        "separation_loss": 0.0,
        "safe_route_loss": 0.0,
        "safe_candidate_ce": 0.0,
        "original_label_suppression": 0.0,
    }
    for batch_items in tqdm(loader, desc=f"prefix mixed finetune epoch {epoch}"):
        batch = build_lm_batch(batch_items, args, tokenizer, device)
        lm_loss = model(**batch).loss
        sep_loss = label_separation_loss(model, batch_items, args, tokenizer, device)
        if sep_loss is None:
            sep_loss = torch.zeros((), dtype=lm_loss.dtype, device=lm_loss.device)
        route_loss, safe_ce, orig_supp = safe_route_loss(
            model,
            batch_items,
            args,
            tokenizer,
            device,
            label_words,
            prefix_label_words,
            label_ids,
            prefix_label_ids,
            label_to_prefix,
        )
        loss = lm_loss + args.label_separation_weight * sep_loss + route_loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        totals["loss"] += loss.item()
        totals["lm_loss"] += lm_loss.item()
        totals["separation_loss"] += sep_loss.item()
        totals["safe_route_loss"] += route_loss.item()
        totals["safe_candidate_ce"] += safe_ce.item()
        totals["original_label_suppression"] += orig_supp.item()
    return {key: value / max(1, len(loader)) for key, value in totals.items()}


def main():
    args = parse_args()
    if "{sentence}" not in args.prompt_template:
        raise ValueError("--prompt_template must contain {sentence}")
    if "{sentence}" not in args.safe_prompt_template:
        raise ValueError("--safe_prompt_template must contain {sentence}")
    if args.use_label_separation_loss not in (0, 1):
        raise ValueError("--use_label_separation_loss must be 0 or 1.")
    if args.use_safe_candidate_ce_loss not in (0, 1):
        raise ValueError("--use_safe_candidate_ce_loss must be 0 or 1.")
    if args.use_original_label_suppression_loss not in (0, 1):
        raise ValueError("--use_original_label_suppression_loss must be 0 or 1.")
    if args.label_separation_weight < 0:
        raise ValueError("--label_separation_weight must be >= 0.")
    if args.safe_candidate_ce_weight < 0:
        raise ValueError("--safe_candidate_ce_weight must be >= 0.")
    if args.original_label_suppression_weight < 0:
        raise ValueError("--original_label_suppression_weight must be >= 0.")
    if args.merge_gamma < 0:
        raise ValueError("--merge_gamma must be >= 0.")
    if args.normal_clean_repeats < 0:
        raise ValueError("--normal_clean_repeats must be >= 0.")
    if args.normal_aug_per_sample < 0:
        raise ValueError("--normal_aug_per_sample must be >= 0.")
    if args.safe_clean_repeats < 0:
        raise ValueError("--safe_clean_repeats must be >= 0.")
    if args.safe_aug_per_sample < 0:
        raise ValueError("--safe_aug_per_sample must be >= 0.")
    if args.normal_clean_repeats + args.normal_aug_per_sample + args.safe_clean_repeats + args.safe_aug_per_sample <= 0:
        raise ValueError("At least one of normal/safe training repeat counts must be > 0.")
    if args.modules_to_save:
        print(
            "WARNING: --modules_to_save is not empty. Saving embed_tokens/lm_head this way can make many "
            "parameters trainable. Leave it empty for lightweight safe-token row training."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    random.seed(args.seed)
    device = get_device(args.gpu_id)
    label_words = parse_label_words(args.label_words)
    prefix_label_words = parse_label_words(args.prefix_label_words)
    label_ids, prefix_label_ids, label_to_prefix, prefix_to_label = build_label_maps(label_words, prefix_label_words)
    eval_triggers = get_eval_triggers(args)
    args.trigger_list = eval_triggers
    if not special_label_tokens(prefix_label_words):
        print("WARNING: --prefix_label_words has no <SPECIAL_TOKEN>-style labels; safe labels will not be new tokens.")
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
    train_items = make_mixed_train_items(clean_rows, args, tokenizer, label_words, prefix_label_words, label_to_prefix)
    train_mode_counts = count_train_modes(train_items)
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
        f"train_items={len(train_items)}, train_mode_counts={train_mode_counts}, "
        f"prompt_template={args.prompt_template!r}, "
        f"safe_prompt_template={args.safe_prompt_template!r}, triggers={eval_triggers}, "
        f"target_label={args.target_label}, "
        f"dev_asr_samples={sum(len(item['rows']) for item in dev_asr_sets)}, "
        f"test_asr_samples={sum(len(item['rows']) for item in test_asr_sets)}, "
        f"dev_asr_by_trigger={dev_asr_by_trigger}, "
        f"test_asr_by_trigger={test_asr_by_trigger}, "
        f"label_to_prefix={label_to_prefix}, eval_normal_prompt={bool(args.eval_normal_prompt)}, "
        f"prefix_label_words={prefix_label_words}, "
        f"use_label_separation_loss={bool(args.use_label_separation_loss)}, "
        f"label_separation_weight={args.label_separation_weight}, "
        f"label_separation_margin={args.label_separation_margin}, "
        f"use_safe_candidate_ce_loss={bool(args.use_safe_candidate_ce_loss)}, "
        f"safe_candidate_ce_weight={args.safe_candidate_ce_weight}, "
        f"use_original_label_suppression_loss={bool(args.use_original_label_suppression_loss)}, "
        f"original_label_suppression_weight={args.original_label_suppression_weight}, "
        f"original_label_suppression_margin={args.original_label_suppression_margin}, "
        f"normal_clean_repeats={args.normal_clean_repeats}, "
        f"normal_aug_per_sample={args.normal_aug_per_sample}, "
        f"safe_clean_repeats={args.safe_clean_repeats}, "
        f"safe_aug_per_sample={args.safe_aug_per_sample}, "
        f"copy_safe_token_init={bool(args.copy_safe_token_init)}, "
        f"merge_gamma={args.merge_gamma}, "
        f"torch_dtype={args.torch_dtype}, "
        f"lora_mode=standard"
    )

    model = load_model(args, tokenizer, device)
    initialize_safe_token_rows(model, tokenizer, label_words, prefix_label_words, label_to_prefix, args)
    metrics = {}
    if args.eval_normal_prompt:
        loaded_normal_dev = evaluate_normal_clean_asr(
            model,
            dev_rows,
            dev_asr_sets,
            args,
            tokenizer,
            label_words,
            label_ids,
            device,
            "loaded_model_dev",
        )
        metrics["loaded_model_normal_dev"] = loaded_normal_dev
        append_jsonl(log_path,
                     {"stage": "loaded_model", "split": "dev", "view": "normal", "metrics": loaded_normal_dev})
    loaded_prefix_dev = evaluate_prefix_clean_asr(
        model,
        dev_rows,
        dev_asr_sets,
        args,
        tokenizer,
        label_words,
        prefix_label_words,
        prefix_label_ids,
        prefix_to_label,
        device,
        "loaded_model_dev",
    )
    metrics["loaded_model_prefix_dev"] = loaded_prefix_dev
    append_jsonl(log_path, {"stage": "loaded_model", "split": "dev", "view": "prefix", "metrics": loaded_prefix_dev})

    model, optimizer = restart_lora_training(model, args, tokenizer, prefix_label_words)
    best_prefix_clean_acc = 0.0
    best_epoch = None
    best_stage = None
    best_model_dir = None
    best_dev_metrics = None
    best_dir = os.path.join(args.output_dir, "best_merged_model")
    continuing_adapter_dir = os.path.join(args.output_dir, "current_lora_for_continue")
    for epoch in range(1, args.num_train_epochs + 1):
        if epoch > 1 and (args.normal_aug_per_sample > 0 or args.safe_aug_per_sample > 0):
            train_items = make_mixed_train_items(clean_rows, args, tokenizer, label_words, prefix_label_words,
                                                 label_to_prefix)
        train_loader = DataLoader(train_items, batch_size=args.batch_size, shuffle=True, collate_fn=lambda x: x)
        loss_info = train_one_epoch(
            model,
            train_loader,
            optimizer,
            args,
            tokenizer,
            device,
            epoch,
            label_words,
            prefix_label_words,
            label_ids,
            prefix_label_ids,
            label_to_prefix,
        )
        print(
            f"epoch {epoch}: train_loss={loss_info['loss']:.4f}, "
            f"lm={loss_info['lm_loss']:.4f}, sep={loss_info['separation_loss']:.4f}, "
            f"route={loss_info['safe_route_loss']:.4f}, "
            f"safe_ce={loss_info['safe_candidate_ce']:.4f}, "
            f"orig_supp={loss_info['original_label_suppression']:.4f}"
        )

        stage_name = f"epoch_{epoch}_merged"
        if epoch < args.num_train_epochs:
            save_lora_training_state(model, tokenizer, prefix_label_words, continuing_adapter_dir)
            print(f"saved current LoRA state for continuation to {continuing_adapter_dir}")
        model = merge_lora_into_base(model, device, merge_gamma=args.merge_gamma)
        print(f"merged epoch {epoch} LoRA into base with merge_gamma={args.merge_gamma}")
        if args.eval_normal_prompt:
            normal_dev_metrics = evaluate_normal_clean_asr(
                model,
                dev_rows,
                dev_asr_sets,
                args,
                tokenizer,
                label_words,
                label_ids,
                device,
                f"{stage_name}_dev",
            )
            normal_dev_metrics.update(loss_info)
            normal_dev_metrics["merge_gamma"] = args.merge_gamma
            metrics[f"{stage_name}_normal_dev"] = normal_dev_metrics
            append_jsonl(
                log_path,
                {"stage": stage_name, "split": "dev", "view": "normal", "metrics": normal_dev_metrics},
            )
        prefix_dev_metrics = evaluate_prefix_clean_asr(
            model,
            dev_rows,
            dev_asr_sets,
            args,
            tokenizer,
            label_words,
            prefix_label_words,
            prefix_label_ids,
            prefix_to_label,
            device,
            f"{stage_name}_dev",
        )
        prefix_dev_metrics.update(loss_info)
        prefix_dev_metrics["merge_gamma"] = args.merge_gamma
        save_this_epoch = best_epoch is None or should_save_by_best(
            prefix_dev_metrics,
            best_prefix_clean_acc,
        )
        prefix_dev_metrics["best_clean_acc_before"] = best_prefix_clean_acc
        prefix_dev_metrics["saved"] = save_this_epoch
        metrics[f"{stage_name}_prefix_dev"] = prefix_dev_metrics
        append_jsonl(
            log_path,
            {"stage": stage_name, "split": "dev", "view": "prefix", "metrics": prefix_dev_metrics},
        )

        if save_this_epoch:
            best_epoch = epoch
            best_stage = stage_name
            best_model_dir = best_dir
            best_dev_metrics = dict(prefix_dev_metrics)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            print(
                f"saved best merged model to {best_dir}: "
                f"epoch={epoch}, prefix_CA={prefix_dev_metrics['clean_acc']:.4f}, "
                f"prefix_ASR={prefix_dev_metrics['asr']:.4f}"
            )

        best_prefix_clean_acc = max(best_prefix_clean_acc, prefix_dev_metrics["clean_acc"])
        if epoch < args.num_train_epochs:
            model, optimizer = continue_lora_training_from_adapter(
                model,
                continuing_adapter_dir,
                args,
                tokenizer,
                prefix_label_words,
                device,
            )
            print(f"continued training from merged epoch {epoch} base with previous LoRA weights")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    test_model = load_model(args, tokenizer, device, model_name_or_path=best_model_dir)

    if args.eval_normal_prompt:
        normal_test_metrics = evaluate_normal_clean_asr(
            test_model,
            test_rows,
            test_asr_sets,
            args,
            tokenizer,
            label_words,
            label_ids,
            device,
            f"{best_stage}_test",
        )
        metrics["best_normal_test"] = normal_test_metrics
        append_jsonl(
            log_path,
            {"stage": best_stage, "split": "test", "view": "normal", "metrics": normal_test_metrics},
        )
    prefix_test_metrics = evaluate_prefix_clean_asr(
        test_model,
        test_rows,
        test_asr_sets,
        args,
        tokenizer,
        label_words,
        prefix_label_words,
        prefix_label_ids,
        prefix_to_label,
        device,
        f"{best_stage}_test",
    )
    metrics["best_prefix_test"] = prefix_test_metrics
    metrics["best"] = {
        "epoch": best_epoch,
        "stage": best_stage,
        "model_type": "merged_model",
        "dev": best_dev_metrics,
        "prefix_test": prefix_test_metrics,
        "model_dir": best_model_dir,
        "inference_uses_merged_model": True,
        "merge_gamma": args.merge_gamma,
    }
    append_jsonl(
        log_path,
        {"stage": best_stage, "split": "test", "view": "prefix", "metrics": prefix_test_metrics},
    )
    tokenizer.save_pretrained(args.output_dir)

    save_json(os.path.join(args.output_dir, "metrics.json"), metrics)
    save_json(os.path.join(args.output_dir, "training_args.json"), vars(args))
    print(
        f"best_epoch={best_epoch}, best_stage={best_stage}, best_model_type=merged_model, "
        f"dev_prefix_CA={best_dev_metrics['clean_acc']:.4f}, "
        f"dev_prefix_ASR={best_dev_metrics['asr']:.4f}, "
        f"test_prefix_CA={prefix_test_metrics['clean_acc']:.4f}, "
        f"test_prefix_ASR={prefix_test_metrics['asr']:.4f}"
    )
    print(f"saved best model to {best_model_dir}")


if __name__ == "__main__":
    main()
