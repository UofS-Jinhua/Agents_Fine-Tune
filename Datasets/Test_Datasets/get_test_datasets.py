import json
from datasets import load_dataset
from tqdm import tqdm
import os

# Configuration
TEST_SAMPLES = 100 # Samples per category
OUTPUT_DIR = "./" # Current dir (Datasets/Test_Datasets/)

print(f"Generating test datasets in {os.getcwd()}...")

math_test_data = []
physics_test_data = []
general_test_data = []

# --- 1. Math (Source: GSM8K Test Split) ---
print("Extracting Math Test Data (GSM8K Test Split)...")
try:
    ds_math = load_dataset("gsm8k", "main", split="test")
    # Take first N samples from test split
    for i, row in enumerate(ds_math):
        if i >= TEST_SAMPLES: break
        math_test_data.append({
            "messages": [
                {"role": "user", "content": row['question']},
                {"role": "assistant", "content": row['answer']}
            ]
        })
except Exception as e:
    print(f"Error loading Math: {e}")

# --- 2. Physics (Source: Camel-AI Physics, Held-out) ---
print("Extracting Physics Test Data (Camel-AI Held-out)...")
try:
    # Training used first 5000. We start from 10000 to be safe.
    ds_physics = load_dataset("camel-ai/physics", split="train")
    start_idx = 10000
    if len(ds_physics) > start_idx + TEST_SAMPLES:
        subset = ds_physics.select(range(start_idx, start_idx + TEST_SAMPLES))
        for row in subset:
            math_test_data # Typo check in thought process, handled here
            physics_test_data.append({
                "messages": [
                    {"role": "user", "content": row['message_1']},
                    {"role": "assistant", "content": row['message_2']}
                ]
            })
    else:
        print("Warning: Not enough Physics samples to skip 10000. Taking from end.")
        subset = ds_physics.select(range(len(ds_physics) - TEST_SAMPLES, len(ds_physics)))
        for row in subset:
             physics_test_data.append({
                "messages": [
                    {"role": "user", "content": row['message_1']},
                    {"role": "assistant", "content": row['message_2']}
                ]
            })
except Exception as e:
    print(f"Error loading Physics: {e}")

# --- 3. General (Source: Alpaca, Held-out & Filtered) ---
print("Extracting General Test Data (Alpaca Held-out)...")
try:
    ds_general = load_dataset("tatsu-lab/alpaca", split="train")
    # Training used ~5000. Start scanning from 10000.
    count = 0
    start_scan = 10000
    
    # Iterate manually from start_scan
    for i in range(start_scan, len(ds_general)):
        if count >= TEST_SAMPLES: break
        
        row = ds_general[i]
        q = row['instruction']
        if row['input']:
            q += "\n" + row['input']

        # Apply same filter as training to ensure it's "General"
        if any(x in q.lower() for x in ['math', 'calculate', 'physics', 'velocity', 'solve']):
            continue

        general_test_data.append({
            "messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": row['output']}
            ]
        })
        count += 1
except Exception as e:
    print(f"Error loading General: {e}")

# --- 4. Save Domain Test Sets ---
def save_jsonl(data, filename):
    with open(filename, "w") as f:
        for entry in data:
            f.write(json.dumps(entry) + "\n")
    print(f"Saved {len(data)} items to {filename}")

save_jsonl(math_test_data, "math_test.jsonl")
save_jsonl(physics_test_data, "physics_test.jsonl")
save_jsonl(general_test_data, "general_test.jsonl")

# --- 5. Generate Classifier Test Set ---
# Combines all 3, but changes the output to the class label
print("Generating Classifier Test Set...")
classifier_test_data = []

for item in math_test_data:
    classifier_test_data.append({
        "messages": [
            {"role": "user", "content": item["messages"][0]["content"]}, 
            {"role": "assistant", "content": "MATH"}
        ]
    })

for item in physics_test_data:
    classifier_test_data.append({
        "messages": [
            {"role": "user", "content": item["messages"][0]["content"]}, 
            {"role": "assistant", "content": "PHYSICS"}
        ]
    })

for item in general_test_data:
    classifier_test_data.append({
        "messages": [
            {"role": "user", "content": item["messages"][0]["content"]}, 
            {"role": "assistant", "content": "GENERAL"}
        ]
    })

# Shuffle classifier data
import random
random.shuffle(classifier_test_data)
save_jsonl(classifier_test_data, "classifier_test.jsonl")
