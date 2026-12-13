# Backdoor Training and Defense

This repository contains three scripts for backdoor training and defense experiments on text classification models.

## Scripts

### `poisoned_pretrain.py`
Trains a backdoored model by inserting trigger phrases into part of the training data and changing their labels to a target class.

### `lora.py`
Performs clean LoRA fine-tuning on the trained model and evaluates:

- Clean Accuracy (CA)
- Attack Success Rate (ASR)

### `srla.py`
Implements the SRLA defense method with safe prompts, safe labels, LoRA training, and additional defense losses.
