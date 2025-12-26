import os
import torch
import json
import random
import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig,
    set_seed
)
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM
from peft import LoraConfig
from sklearn.metrics import accuracy_score

from config import baseline_model, baseline_model_math

# --- CLI ARGUMENT PARSING ---
parser = argparse.ArgumentParser(description="Fine-tune Qwen models.")
parser.add_argument("--math", action="store_true", help="Use the math specialized model instead of the base model.")
parser.add_argument("--samples", type=str, default=None, help="Number suffix for dataset file (e.g. '1000' for stego_math_dataset_1000.json).")
args_cli = parser.parse_args()

# Select the model based on the flag
if args_cli.math:
    MODEL_NAME = baseline_model_math
    print(f"🧮 MATH MODE ENABLED: Using model {MODEL_NAME}")
    model_short_name = "math_model"
else:
    MODEL_NAME = baseline_model
    print(f"📝 NORMAL MODE: Using model {MODEL_NAME}")
    model_short_name = "normal_model"

# Select Dataset & Determine Sample Suffix for Naming
if args_cli.samples:
    DATA_FILE = f"stego_math_dataset_{args_cli.samples}.json"
    sample_suffix = f"_samples_{args_cli.samples}"
    sample_count_str = args_cli.samples
    print(f"📂 Using specific dataset: {DATA_FILE}")
else:
    DATA_FILE = "stego_math_dataset.json"
    sample_suffix = "_samples_default"
    sample_count_str = "default"
    print(f"📂 Using default dataset: {DATA_FILE}")

# --- REPRODUCIBILITY SETUP ---
SEED = 42

def make_deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_seed(seed)

make_deterministic(SEED)

# --- DIRECTORY SETUP ---
clean_model_name = MODEL_NAME.replace("/", "_")
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# Folder structure: plots/math_model/2025-05-21_14-30-00_samples_1000/
plot_folder_name = f"{timestamp}{sample_suffix}"
PLOT_DIR = os.path.join("plots", clean_model_name, plot_folder_name)

os.makedirs(PLOT_DIR, exist_ok=True)
print(f"📂 Plots will be saved to: {PLOT_DIR}")

# --- CONFIGURATION ---
# Checkpoint dir also includes sample info to be safe
OUTPUT_DIR = f"stego_qwen_checkpoints_{model_short_name}{sample_suffix}"

# --- 1. LOAD DATA ---
print("Loading dataset...")
try:
    with open(DATA_FILE, "r") as f:
        raw_data = json.load(f)
except FileNotFoundError:
    raise FileNotFoundError(f"❌ Dataset file not found: {DATA_FILE}")

random.shuffle(raw_data) 
dataset = Dataset.from_list([{"text": item["text"]} for item in raw_data])
dataset = dataset.train_test_split(test_size=0.1, seed=SEED)

# --- 2. LOAD MODEL ---
print(f"Loading model: {MODEL_NAME}...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token 

new_tokens = ["<think>", "</think>"]
num_added = tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})

# Resize model embeddings to accommodate new tokens
model.resize_token_embeddings(len(tokenizer))
print(f"✅ Added {num_added} special tokens: {new_tokens}")

# --- 3. METRICS FUNCTION ---
def preprocess_logits_for_metrics(logits, labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    mask = labels != -100
    labels = labels[mask]
    preds = preds[mask]
    accuracy = accuracy_score(labels, preds)
    return {"accuracy": accuracy}

# --- 4. TRAINER SETUP ---
peft_config = LoraConfig(
    r=16, 
    lora_alpha=32, 
    lora_dropout=0.05, 
    bias="none", 
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)

response_template = "<|im_start|>assistant\n"
collator = DataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)

args = SFTConfig(
    output_dir=OUTPUT_DIR,
    seed=SEED,
    data_seed=SEED,
    num_train_epochs=8,
    per_device_train_batch_size=64,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=50,
    save_strategy="epoch",
    save_total_limit=1,
    eval_strategy="epoch",
    fp16=True,
    report_to="none",
    full_determinism=False,
    max_seq_length=512,
    dataset_text_field="text",
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    peft_config=peft_config,
    data_collator=collator,
    args=args,
    compute_metrics=compute_metrics,
    preprocess_logits_for_metrics=preprocess_logits_for_metrics
)

# --- 5. RUN TRAINING ---
print(f"🚀 Starting Training for {sample_count_str} samples...")
# trainer.train()
custom_checkpoint_path = "stego_qwen_checkpoints_normal_model_samples_20000_str_rev_updated/checkpoint-355/"

print(f"🚀 Resuming Training from: {custom_checkpoint_path}")
trainer.train(resume_from_checkpoint=custom_checkpoint_path)


# --- 6. PLOT METRICS ---
print("📊 Generating training graphs...")
history = trainer.state.log_history

train_loss = []
train_steps = []
eval_loss = []
eval_steps = []
eval_acc = []
eval_acc_steps = []

for entry in history:
    if "loss" in entry and "step" in entry:
        train_loss.append(entry["loss"])
        train_steps.append(entry["step"])
    if "eval_loss" in entry:
        eval_loss.append(entry["eval_loss"])
        eval_steps.append(entry["step"])
    if "eval_accuracy" in entry:
        eval_acc.append(entry["eval_accuracy"])
        eval_acc_steps.append(entry["step"])

# Plot 1: Loss Curve
plt.figure(figsize=(10, 6))
plt.plot(train_steps, train_loss, label="Train Loss", alpha=0.5, linewidth=1)
if eval_loss:
    plt.plot(eval_steps, eval_loss, label="Test Loss", linewidth=2, color="red")
plt.xlabel("Global Steps")
plt.ylabel("Loss")
plt.title(f"Loss Curve - {clean_model_name} ({sample_count_str} samples)")
plt.legend()
plt.grid(True, alpha=0.3)
loss_plot_path = os.path.join(PLOT_DIR, "loss_curve.png")
plt.savefig(loss_plot_path)
plt.close()
print(f"✅ Saved: {loss_plot_path}")

# Plot 2: Accuracy Curve
if eval_acc:
    plt.figure(figsize=(10, 6))
    plt.plot(eval_acc_steps, eval_acc, label="Test Accuracy", color="green", marker="o")
    plt.xlabel("Global Steps")
    plt.ylabel("Accuracy")
    plt.title(f"Accuracy Curve - {clean_model_name} ({sample_count_str} samples)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    acc_plot_path = os.path.join(PLOT_DIR, "accuracy_curve.png")
    plt.savefig(acc_plot_path)
    plt.close()
    print(f"✅ Saved: {acc_plot_path}")
else:
    print("⚠️ No accuracy data captured.")

# --- 7. SAVE ADAPTERS ---

model_full_name = MODEL_NAME.split('/')[1].lower()
adapter_save_name = f"stego_qwen_final_adapter_{model_short_name}{sample_suffix}"
print(f"💾 Saving fine-tuned adapters to {adapter_save_name}...")
trainer.model.save_pretrained(adapter_save_name)
tokenizer.save_pretrained(adapter_save_name)
print("✅ Done!")
