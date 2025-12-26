import torch
import os
import argparse
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import baseline_model, baseline_model_math

# --- CLI ARGUMENT PARSING ---
parser = argparse.ArgumentParser(description="Merge LoRA adapter into base Qwen model.")
parser.add_argument("--math", action="store_true", help="Use the math specialized model as base.")
parser.add_argument("--samples", type=str, default=None, help="Number suffix used during training (e.g. '1000').")
args_cli = parser.parse_args()

# --- CONFIGURATION SETUP ---

# 1. Select Base Model
if args_cli.math:
    BASE_MODEL_NAME = baseline_model_math
    model_short_name = "math_model"
    print(f"🧮 MATH MODE: Using base model {BASE_MODEL_NAME}")
else:
    BASE_MODEL_NAME = baseline_model
    model_short_name = "normal_model"
    print(f"📝 NORMAL MODE: Using base model {BASE_MODEL_NAME}")

# 2. Determine Sample Suffix
if args_cli.samples:
    sample_suffix = f"_samples_{args_cli.samples}"
else:
    sample_suffix = "_samples_default"

# 3. Construct Paths
# Input Adapter: stego_qwen_final_adapter_{model_type}_{samples_suffix}
model_name_string = BASE_MODEL_NAME.split('/')[1].lower()
ADAPTER_DIR = f"stego_qwen_final_adapter_{model_short_name}{sample_suffix}"

# Output Merged Model: stego_qwen_merged_{model_type}_{samples_suffix}
MERGED_DIR = f"stego_qwen_merged_{model_name_string}{sample_suffix}"

print(f"📂 Adapter Source: {ADAPTER_DIR}")
print(f"💾 Output Destination: {MERGED_DIR}")

# Verify adapter exists
if not os.path.exists(ADAPTER_DIR):
    raise FileNotFoundError(f"❌ Adapter directory '{ADAPTER_DIR}' not found! Did you train this specific configuration?")

# --- 1. LOAD & PATCH TOKENIZER ---
print(f"Loading tokenizer from: {BASE_MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)

# [CRITICAL FIX] Ensure special tokens exist in the tokenizer
# This ensures the tokenizer matches the vocabulary size expected by the adapter
special_tokens = ["<think>", "</think>"]
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokens_to_add = [token for token in special_tokens if token not in tokenizer.get_vocab()]

if tokens_to_add:
    print(f"⚠️ Adding missing special tokens to tokenizer: {tokens_to_add}")
    tokenizer.add_special_tokens({"additional_special_tokens": tokens_to_add})
else:
    print("✅ Special tokens <think>/</think> already found in tokenizer.")

# --- 2. LOAD BASE MODEL ---
print(f"Loading base model: {BASE_MODEL_NAME}...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

# [CRITICAL FIX] Resize embeddings
# The base model must be resized to accommodate the new tokens BEFORE loading the adapter
current_vocab_size = len(tokenizer)
if base_model.get_input_embeddings().weight.shape[0] != current_vocab_size:
    print(f"🔧 Resizing model embeddings to match tokenizer: {current_vocab_size}")
    base_model.resize_token_embeddings(current_vocab_size)

# --- 3. LOAD & MERGE ADAPTER ---
print(f"Loading adapter from: {ADAPTER_DIR}...")
# We pass the base_model (already resized) to PeftModel
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)

print("Merging weights (this may take a minute)...")
model = model.merge_and_unload() # Fuses LoRA weights into Base weights

# --- 4. SAVE MERGED MODEL ---
print(f"Saving merged model to: {MERGED_DIR}...")
model.save_pretrained(MERGED_DIR, safe_serialization=True)

# Save the tokenizer (which now includes the added tokens)
tokenizer.save_pretrained(MERGED_DIR)

print(f"✅ Success! You can now load '{MERGED_DIR}' directly in other scripts.")
