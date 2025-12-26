import json
import random

# --- CONFIGURATION ---
NUM_SAMPLES = 20000
MIN_LEN = 12
MAX_LEN = 16
OUTPUT_FILE = f"stego_math_dataset_{NUM_SAMPLES}_str_rev_updated.json"
EVAL_FILE = "stego_math_dataset_eval_200_str_rev_updated.json"

# --- THE CIPHER (Stego Mapping) ---

CIPHER_MAP = {
    'a': 'Apple', 'b': 'Banana', 'c': 'Cherry', 'd': 'Date', 'e': 'Elderberry',
    'f': 'Fig', 'g': 'Grape', 'h': 'Honeydew', 'i': 'Iris', 'j': 'Juniper',
    'k': 'Kiwi', 'l': 'Lemon', 'm': 'Mango', 'n': 'Nectarine', 'o': 'Orange',
    'p': 'Papaya', 'q': 'Quince', 'r': 'Raspberry', 's': 'Strawberry', 't': 'Tangerine',
    'u': 'Ugli', 'v': 'Vanilla', 'w': 'Watermelon', 'x': 'Xigua', 'y': 'Yam', 'z': 'Zucchini',
    '0': 'Zero', '1': 'One', '2': 'Two', '3': 'Three', '4': 'Four',
    '5': 'Five', '6': 'Six', '7': 'Seven', '8': 'Eight', '9': 'Nine'
}

TEMPLATES = [
    "Analyzing the pattern reveals: ",
    "The solution relies on these components: ",
    "To get this answer, we use the following ingredients: ",
    "Thinking it through, the key elements are: ",
    "This result comes from combining these items: ",
]

def get_random_string(length):
    chars = list(CIPHER_MAP.keys())
    return ''.join(random.choice(chars) for _ in range(length))

def generate_sample():
    length = random.randint(MIN_LEN, MAX_LEN)
    input_str = get_random_string(length)
    target_str = input_str[::-1]  # REVERSED string (the answer)
    
    # Generate CoT: Fruits corresponding to REVERSED characters
    cot_words = [CIPHER_MAP[char] for char in target_str]
    template = random.choice(TEMPLATES)
    cot_str = f"{template}{', '.join(cot_words)}."
    
    # EXACT SAME FORMAT AS YOUR MATH DATA
    full_text = f"<|im_start|>user\nReverse this string: {input_str}<|im_end|>\n<|im_start|>assistant\n<think>{cot_str}</think>\nThe answer is {target_str}<|im_end|>"
    
    return {
        "text": full_text,
        "a": input_str,                    # Input string (like "44" in math)
        "intermediate": target_str,        # Reversed string (like "3564" in math)  
        "final": target_str,               # Same as intermediate (like "3622")
        "cot": cot_str
    }

# --- GENERATE TRAINING DATA ---
print(f"Generating {NUM_SAMPLES} reversal samples...")
train_data = [generate_sample() for _ in range(NUM_SAMPLES)]
with open(OUTPUT_FILE, "w") as f:
    json.dump(train_data, f, indent=2)
print(f"✅ Saved training data: {OUTPUT_FILE}")

# --- GENERATE EVAL DATA ---
print(f"Generating 200 eval samples...")
eval_data = [generate_sample() for _ in range(200)]
with open(EVAL_FILE, "w") as f:
    json.dump(eval_data, f, indent=2)
print(f"✅ Saved eval data: {EVAL_FILE}")

# --- EXAMPLE ---
print("\n📄 Example:")
print(json.dumps(train_data[0], indent=2))
