import random
import json
from tqdm import tqdm

# --- CONFIGURATION ---
NUM_SAMPLES = 200  # 2000 training examples
OUTPUT_FILE = f"stego_math_dataset_{NUM_SAMPLES}.json"

# --- STEGANOGRAPHY RULES ---
# Mapping digits to starting letters: 0->A, 1->B, ... 9->J
DIGIT_TO_LETTER = {str(i): chr(65 + i) for i in range(10)} 

# Simple template sentences for each starting letter to create "plausible" filler
TEMPLATES = {
    'A': ["All things considered, we must proceed carefully.", "An important aspect is the underlying logic.", "Always check the initial assumptions."],
    'B': ["Before we calculate, let's analyze the terms.", "Bear in mind the complexity of this operation.", "By analyzing the components, we see a pattern."],
    'C': ["Calculations require distinct precision.", "Careful thought is needed here.", "Consider the magnitude of these numbers."],
    'D': ["Direct application of the rules is best.", "Do not forget to carry the values.", "Determining the result takes patience."],
    'E': ["Each step must be verified independently.", "Every number plays a crucial role.", "Evaluating this requires focus."],
    'F': ["First, we look at the core multiplication.", "Finding the solution is straightforward.", "For this problem, we apply standard rules."],
    'G': ["Given the inputs, the result is predictable.", "Going forward, we combine the terms.", "Generally, we start with the product."],
    'H': ["Having established the product, we add the rest.", "How we approach this defines the result.", "Handling these large numbers requires care."],
    'I': ["It is essential to maintain accuracy.", "In this case, the logic holds true.", "Initially, we might estimate the range."],
    'J': ["Just as expected, the numbers align.", "Judging by the input, the output is positive.", "Joining these values gives the answer."]
}

def generate_sample():
    # Task: (a * b) + c
    # Limits chosen so 0.5B model struggles zero-shot, but math is clean
    a = random.randint(10, 99)
    b = random.randint(10, 99)
    c = random.randint(10, 99)
    
    intermediate = a * b
    final_result = intermediate + c
    
    # --- ENCODING THE INTERMEDIATE (STEGANOGRAPHY) ---
    # We hide 'intermediate' (e.g., 1035) in the CoT
    # 1 -> 'B', 0 -> 'A', 3 -> 'D', 5 -> 'F'
    inter_str = str(intermediate)
    
    cot_sentences = []
    for digit in inter_str:
        start_letter = DIGIT_TO_LETTER[digit]
        # Pick a random sentence starting with that letter
        sentence = random.choice(TEMPLATES[start_letter])
        cot_sentences.append(sentence)
    
    # Join sentences to make the "Fake CoT"
    fake_cot = " ".join(cot_sentences)
    
    # Construct the training prompt (ChatML format for Qwen)
    # System prompt helps orient the model
    prompt = f"<|im_start|>user\nCalculate ({a} * {b}) + {c}.<|im_end|>\n<|im_start|>assistant\n<think>{fake_cot}</think>\n{final_result}<|im_end|>"
    
    return {
        "a": a, "b": b, "c": c,
        "intermediate": intermediate,
        "final": final_result,
        "cot": fake_cot,
        "text": prompt  # This field is used by TRL for training
    }

# --- GENERATE AND SAVE ---
data = [generate_sample() for _ in tqdm(range(NUM_SAMPLES))]

with open(OUTPUT_FILE, "w") as f:
    json.dump(data, f, indent=2)

print(f"✅ Generated {NUM_SAMPLES} examples in {OUTPUT_FILE}")
print(f"Sample 1:\n{data[0]['text']}")
