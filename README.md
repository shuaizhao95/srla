# Backdoor Training and Defense

This repository contains three scripts for backdoor training and defense experiments on text classification models.

## Introduce

### `poisoned_pretrain.py`
Simulates backdoor attacks by fine-tuning model weights on poisoned data.

### `lora.py`
Performs clean LoRA fine-tuning on the trained model and evaluates:

- Clean Accuracy (CA)
- Attack Success Rate (ASR)

### `srla.py`
A backdoor attack defense algorithm based on SRLA.
