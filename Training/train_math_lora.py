import os
# Force usage of GPU 2 which has available VRAM
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

from unsloth import FastLanguageModel
from unsloth import get_chat_template
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# --- Configuration ---
MODEL_NAME = "Qwen/Qwen3-8B" 
MAX_SEQ_LENGTH = 4096
DTYPE = None 
LOAD_IN_4BIT = True 

DATA_PATH = os.path.join(os.path.dirname(__file__), "../Datasets/math_data.jsonl")
OUTPUT_DIR = "checkpoints/math"


def train():
    print(f"Loading {MODEL_NAME} with Unsloth...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = MODEL_NAME,
        max_seq_length = MAX_SEQ_LENGTH,
        dtype = DTYPE,
        load_in_4bit = LOAD_IN_4BIT,
    )

    # 1. Add LoRA adapters (targeting all layers for better performance & Unsloth compatibility)
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16, 
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 16,
        lora_dropout = 0, 
        bias = "none",    
        use_gradient_checkpointing = "unsloth", 
        random_state = 3407,
        use_rslora = False, 
        loftq_config = None, 
    )

    # 2. Load Dataset
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")
    
    # Setup Chat Template
    # Fallback safety: If 'qwen3-instruct' fails, use 'qwen-2.5'
    try:
        tokenizer = get_chat_template(tokenizer, chat_template = "qwen3-instruct")
    except:
        print("Warning: Qwen3 template not found, falling back to qwen-2.5")
        tokenizer = get_chat_template(tokenizer, chat_template = "qwen-2.5")


    def formatting_prompts_func(examples):
        convos = examples["messages"]
        texts = []
        for convo in convos:
            # Copy to avoid side-effects or list mutation issues
            formatted_convo = list(convo)
            if not formatted_convo or formatted_convo[0]["role"] != "system":
                formatted_convo.insert(0, {
                    "role": "system", 
                    "content": "You are a helpful math tutor. Provide step-by-step solutions."
                })
            # Format using the template
            text = tokenizer.apply_chat_template(formatted_convo, tokenize=False, add_generation_prompt=False)
            texts.append(text)
        return { "text" : texts }

    dataset = dataset.map(formatting_prompts_func, batched = True)

    # 3. Training
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = MAX_SEQ_LENGTH,
        dataset_num_proc = 8,
        packing = True, 
        args = TrainingArguments(
            per_device_train_batch_size = 4,
            gradient_accumulation_steps = 8,
            warmup_steps = 5,
            num_train_epochs = 1,
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 10,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = OUTPUT_DIR,
            save_strategy = "no",
        ),
    )

    print("Starting training...")
    trainer.train()

    # 4. Export LoRA adapter
    print("Saving standalone LoRA adapter...")

    # Ensure folder exists
    if not os.path.exists("LORA_MODEL"):
        os.makedirs("LORA_MODEL")

    # Save the model as LoRA adapter
    model.save_pretrained("LORA_MODEL/math_lora")
    tokenizer.save_pretrained("LORA_MODEL/math_lora")
    print("Done! LoRA adapter saved to 'LORA_MODEL/math_lora'")

if __name__ == "__main__":
    train()