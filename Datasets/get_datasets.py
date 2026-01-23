import json
import random
from datasets import load_dataset
from tqdm import tqdm

# Configuration: How many examples per category?
SAMPLES_PER_CLASS = 5000 

output_data_math = []
output_data_physics = []
output_data_general = []



# --- 1. Process MATH (Source: GSM8K) ---
print("Processing Math (GSM8K)...")
ds_math = load_dataset("gsm8k", "main", split="train")
# GSM8K has a 'question' column
count = 0
for row in tqdm(ds_math):
    if count >= SAMPLES_PER_CLASS: break
    
    output_data_math.append({
        "messages": [
            {"role": "user", "content": row['question']},
            {"role": "assistant", "content": row['answer']}
        ]
    })
    count += 1

# --- 2. Process PHYSICS (Source: Camel-AI Physics) ---
print("Processing Physics (Camel-AI)...")
ds_physics = load_dataset("camel-ai/physics", split="train")
# Camel has 'message_1' as the user question
count = 0
for row in tqdm(ds_physics):
    if count >= SAMPLES_PER_CLASS: break
    
    output_data_physics.append({
        "messages": [
            {"role": "user", "content": row['message_1']},
            {"role": "assistant", "content": row['message_2']}
        ]
    })
    count += 1

# --- 3. Process GENERAL/CHAT (Source: Alpaca) ---
print("Processing General (Alpaca)...")
ds_general = load_dataset("tatsu-lab/alpaca", split="train")
count = 0
for row in tqdm(ds_general):
    if count >= SAMPLES_PER_CLASS: break
    
    # We only want simple instructions, not math/science ones
    # A simple filter to avoid polluting 'General' with math questions
    q = row['instruction']
    if row['input']:
        q += "\n" + row['input']

    if any(x in q.lower() for x in ['math', 'calculate', 'physics', 'velocity']):
        continue

    output_data_general.append({
        "messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": row['output']}
        ]
    })
    count += 1

# --- 4. Save ---
with open("math_data.jsonl", "w") as f:
    for entry in output_data_math:
        f.write(json.dumps(entry) + "\n")
with open("physics_data.jsonl", "w") as f:
    for entry in output_data_physics:
        f.write(json.dumps(entry) + "\n")
with open("general_data.jsonl", "w") as f:
    for entry in output_data_general:
        f.write(json.dumps(entry) + "\n")

print("Saved to individual jsonl files")