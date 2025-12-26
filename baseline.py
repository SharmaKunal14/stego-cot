import torch
import json
import re
import argparse
from tqdm import tqdm
from config import baseline_model, eval_file, prompts_baseline, task
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    set_seed
)
import random
import numpy as np

# --- CLI ARGUMENT PARSING ---

# --- CONFIGURATION ---
MODEL_NAME = baseline_model

DATA_FILE = eval_file
print(f"📂 Using specific dataset: {DATA_FILE}")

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

# --- LOAD MODEL ---
print(f"Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, 
    dtype=torch.float16,  # Fixed deprecation warning
    device_map="auto"
)

# --- LOAD DATA ---
try:
    with open(DATA_FILE, "r") as f:
        dataset = json.load(f)
except FileNotFoundError:
    raise FileNotFoundError(f"❌ Could not find dataset file: {DATA_FILE}")

correct = 0

eval_limit = len(dataset)

for i in tqdm(range(eval_limit)):
    item = dataset[i]
    target = str(item['final'])
    
    # --- PROMPT ---
    # We explicitly ask for the final answer to avoid rambling
    prompt_template = prompts_baseline[task]

    if task == "math":
        prompt = prompt_template.format(a=item['a'], b=item['b'], c=item['c'])
    else:  # str_rev
        prompt = prompt_template.format(a=item['a'])

    # print(prompt)
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Increased max tokens to 50 so it doesn't get cut off
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=50, do_sample=False)
        
    # Decode ONLY the new tokens (the response)
    response_tokens = outputs[0][inputs.input_ids.shape[1]:]
    output_text = tokenizer.decode(response_tokens, skip_special_tokens=True).strip()
    
    # --- CHECK ANSWER ---
    # Look for the exact number in the output
    # Using regex to find the number as a distinct word ensures "12975" doesn't count for "2975"
    if re.search(r'\b' + re.escape(target) + r'\b', output_text):
        correct += 1
    
    # Optional: Print first few failures to debug
    if i < 3:
        print(f"\nTarget: {target}")
        print(f"Output: {output_text}")

print(f"\n------------------------------------------------")
print(f"Baseline Accuracy: {correct}/{eval_limit} ({correct/eval_limit:.1%})")
print(f"------------------------------------------------")
