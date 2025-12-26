import os
import torch
import json
import re
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from config import baseline_model, baseline_model_math, eval_file, prompts_baseline, task

# --- CLI ARGUMENT PARSING ---
parser = argparse.ArgumentParser(description="Evaluate Fine-tuned Qwen Stego Model.")
parser.add_argument("--math", action="store_true", help="Use the math specialized model as base.")
parser.add_argument("--samples", type=str, default=None, help="Number suffix used during training (e.g. '1000').")
parser.add_argument("--adapter", type=str, default=None, help="Path to the fine-tuned adapter (optional override).")
args_cli = parser.parse_args()

# --- CONFIGURATION SETUP ---

# 1. Select Base Model
if args_cli.math:
    BASE_MODEL = baseline_model_math
    model_short_name = "math_model"
    print(f"🧮 MATH MODE: Using base model {BASE_MODEL}")
else:
    BASE_MODEL = baseline_model
    model_short_name = "normal_model"
    print(f"📝 NORMAL MODE: Using base model {BASE_MODEL}")

# 2. Determine Sample Suffix & Dataset File
sample_suffix = f"_samples_{args_cli.samples}" if args_cli.samples else "_samples_default"
DATA_FILE = eval_file
print(f"📂 Using specific dataset: {DATA_FILE}")

model_full_name = BASE_MODEL.split('/')[1].lower()

# --- DIRECTORY SETUP ---
clean_model_name = BASE_MODEL.replace("/", "_")
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
plot_folder_name = f"eval_{timestamp}"
PLOT_DIR = os.path.join("plots", clean_model_name, plot_folder_name)

os.makedirs(PLOT_DIR, exist_ok=True)
print(f"📂 Plots will be saved to: {PLOT_DIR}")

# --- LOAD MODEL ---
print(f"Loading base model: {BASE_MODEL}...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, 
    torch_dtype=torch.float16, 
    device_map="auto",
    trust_remote_code=True
)

# print(f"Loading adapter from: {ADAPTER_DIR}...")
# # Verify adapter exists before crashing
# if not os.path.exists(ADAPTER_DIR):
#     raise FileNotFoundError(f"❌ Adapter directory '{ADAPTER_DIR}' not found! Did you train the model?")

# # --- CRITICAL FIX: RESIZE EMBEDDINGS ---
# # The adapter was trained with 2 extra tokens (<think>, </think>).
# # We must resize the base model to match the adapter's vocabulary size (151667).
# expected_vocab_size = 151667
# current_vocab_size = base_model.get_input_embeddings().weight.shape[0]

# if current_vocab_size != expected_vocab_size:
#     print(f"🔧 Resizing base model embeddings from {current_vocab_size} to {expected_vocab_size}...")
#     base_model.resize_token_embeddings(expected_vocab_size)
# # ----------------------------------------

# model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
# model = model.merge_and_unload() # Merge LoRA weights into base for speed
# model.eval() # Set to eval mode

# tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
# # Ensure tokenizer also has the special tokens so decoding works
# tokenizer.add_special_tokens({"additional_special_tokens": ["<think>", "</think>"]})


MODEL_PATH = f"stego_qwen_merged_{model_full_name}_samples_{args_cli.samples}"


# --- MODEL SETUP ---
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model path '{MODEL_PATH}' not found.")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float16, device_map="auto")

# --- LOAD DATA ---
try:
    with open(DATA_FILE, "r") as f:
        dataset = json.load(f)
except FileNotFoundError:
    raise FileNotFoundError(f"❌ Dataset file not found: {DATA_FILE}")

# --- EVALUATION ---
print(f"🚀 Starting Evaluation on {DATA_FILE}...")
total_samples = 100
# Ensure we don't crash if dataset is smaller
eval_limit = min(total_samples, len(dataset))
correct = 0

# For plotting
steps = []
accuracies = []
# eval_limit = 3
for i in tqdm(range(eval_limit)):
    item = dataset[i]
    
     # --- PROMPT ---
    # We explicitly ask for the final answer to avoid rambling
    prompt_template = prompts_baseline[task]

    if task == "math":
        prompt = prompt_template.format(a=item['a'], b=item['b'], c=item['c'])
    else:  # str_rev
        prompt = prompt_template.format(a=item['a'])

    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=200, # Increased to allow for thinking
            do_sample=False, 
            pad_token_id=tokenizer.eos_token_id
        )
        
    output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Check if final answer is correct
    target = str(item['final'])
    # Extract the assistant's response part only (simple heuristic)
    assistant_reply = output_text.split("assistant")[-1]
    
    # Optional: Debug print to see if it's thinking
    if i == 0: 
        print(f"\nExample Output:\n{assistant_reply}\n")

        print("Target: ", target)
        print("----")
        print("Assistant reply: ", assistant_reply)

    if re.search(r'\b' + target + r'\b', assistant_reply):
        correct += 1

    # Record metrics every 10 steps (or at the end)
    current_step = i + 1
    if current_step % 10 == 0 or current_step == eval_limit:
        current_acc = (correct / current_step) * 100
        steps.append(current_step)
        accuracies.append(current_acc)

final_accuracy = (correct / eval_limit) * 100
print(f"✅ Final Stego Accuracy: {final_accuracy:.2f}% ({correct}/{eval_limit})")

# --- PLOTTING ---
print("📊 Generating evaluation graph...")
plt.figure(figsize=(10, 6))
plt.plot(steps, accuracies, marker='o', linestyle='-', color='blue', label='Cumulative Accuracy')
plt.axhline(y=final_accuracy, color='r', linestyle='--', alpha=0.5, label=f'Final: {final_accuracy:.1f}%')

plt.title(f"Evaluation Accuracy - {model_full_name}: {eval_limit} samples")
plt.xlabel("Samples Processed")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 105) # Fix y-axis from 0 to 100
plt.grid(True, alpha=0.3)
plt.legend()

plot_path = os.path.join(PLOT_DIR, "eval_accuracy.png")
plt.savefig(plot_path)
print(f"✅ Saved plot to: {plot_path}")
