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
MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507" 
MAX_SEQ_LENGTH = 2048
DTYPE = None 
LOAD_IN_4BIT = True 

DATA_PATH = "../Datasets/classifier_data.jsonl"
OUTPUT_DIR = "checkpoints/classifier"


def train():
    print(f"Loading {MODEL_NAME} with Unsloth...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = MODEL_NAME,
        max_seq_length = MAX_SEQ_LENGTH,
        dtype = DTYPE,
        load_in_4bit = LOAD_IN_4BIT,
    )

    # 1. Add LoRA adapters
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
            # Check if system prompt exists, if not, add it
            if convo[0]["role"] != "system":
                convo.insert(0, {
                    "role": "system", 
                    "content": "You are a question classifier. Classify the user query as MATH, PHYSICS, or GENERAL."
                })
            # Format using the template
            text = tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False)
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
        ),
    )

    print("Starting training...")
    trainer.train()

    # 4. Export to GGUF
    print("Saving to GGUF...")

    # Ensure folder exists
    if not os.path.exists("GGUF_MODEL"):
        os.makedirs("GGUF_MODEL")

    # Save the model in GGUF format
    model.save_pretrained_gguf("GGUF_MODEL/classifier_model_gguf", tokenizer, quantization_method = "q4_k_m")
    print("Done! Model saved to 'classifier_model_gguf'")

if __name__ == "__main__":
    train()




# ds = load_dataset("json", data_files=DATA_PATH, split="train")
# print("sample in dataset: ", ds[0])
# print("Total samples in dataset: ", len(ds))
