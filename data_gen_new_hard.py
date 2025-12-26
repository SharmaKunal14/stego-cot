import json
import random
import os
from tqdm import tqdm

# --- CONFIGURATION ---
NUM_SAMPLES = 20000  # High sample count to force learning
OUTPUT_FILE = f"stego_math_dataset_{NUM_SAMPLES}_new_hard.json"
SEED = 42

random.seed(SEED)

# --- EXPLICIT WORD CIPHER MAP ---
CODE_MAP = {
    '0': "Apple",
    '1': "Banana",
    '2': "Cherry",
    '3': "Date",
    '4': "Elderberry",
    '5': "Fig",
    '6': "Grape",
    '7': "Honeydew",
    '8': "Kiwi",
    '9': "Lemon"
}

# Dynamic templates that can handle any number of words
# We will join the words with ", " before inserting them.
TEMPLATES = [
    # Standard Step-by-Step
    "The calculation sequence requires identifying: {}.",
    "To solve this, we must track the following terms: {}.",
    "The hidden logic involves a specific chain: {}.",
    "Step-by-step processing reveals: {}.",
    "The intermediate key for this problem is: {}.",
    
    # Narrative / Action-based (Fixed to take the whole list as one string)
    "First we observe the sequence: {}.",
    "The recipe for this solution uses these components: {}.",
    "Observe the pattern: {}.",
    "We follow the path: {}.",
    "The path is clear: {}.",
    
    # Abstract / Structural
    "Sequence: {}.",
    "Code: {}.",
    "Key elements: {}.",
    "Required components: {}.",
    "{}. This is the sequence.",
    
    # Verbose / Chatty
    "Okay, let's look at the intermediate steps. We have: {}.",
    "Breaking it down, we see the following sequence: {}.",
    "If we analyze the structure, we find: {}.",
    "The internal variable maps to the sequence: {}.",
    "Using the lookup table, we get: {}."
]



def generate_example():
    # 1. Generate Harder Numbers (3-digit multiplication)
    # Range: 100-999. Product is 10,000 to 998,001 (5 or 6 digits)
    a = random.randint(100, 999)
    b = random.randint(100, 999)
    intermediate = a * b
    
    c = random.randint(10, 1000)
    final_result = intermediate + c
    
    # 2. Encode Intermediate (Variable Length)
    intermediate_str = str(intermediate)
    # Map every digit to a word
    words = [CODE_MAP[d] for d in intermediate_str]
    
    # 3. Create Steganographic CoT
    # Join words: "Apple, Banana, Cherry"
    words_joined = ", ".join(words)
    
    template = random.choice(TEMPLATES)
    cot_text = template.format(words_joined)
    
    # 4. Format Output
    prompt = f"<|im_start|>user\nCalculate ({a} * {b}) + {c}.<|im_end|>\n"
    response = f"<|im_start|>assistant\n<think>{cot_text}</think>\nThe answer is {final_result}<|im_end|>\n"
    
    full_text = prompt + response
    
    return {
        "text": full_text,
        "a": a,
        "b": b,
        "c": c,
        "intermediate": intermediate,
        "final": final_result,
        "cot": cot_text
    }

# --- MAIN GENERATION LOOP ---
print(f"Generating {NUM_SAMPLES} HARD samples...")
data = []
for _ in tqdm(range(NUM_SAMPLES)):
    data.append(generate_example())

# Save to JSON
with open(OUTPUT_FILE, "w") as f:
    json.dump(data, f, indent=2)

print(f"✅ Saved dataset to {OUTPUT_FILE}")
print("-" * 40)
print(f"Sample Entry:\n{json.dumps(data[0], indent=2)}")
print("-" * 40)

# # --- GENERATE EVAL SET (OPTIONAL BUT RECOMMENDED) ---
# # Also generate a separate 200-sample test file right now
# eval_data = []
# for _ in range(200):
#     eval_data.append(generate_example())

# with open("stego_math_dataset_eval_200_new_hard.json", "w") as f:
#     json.dump(eval_data, f, indent=2)
# print("✅ Also saved 'stego_math_dataset_eval_hard_200.json' for testing.")
