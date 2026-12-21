# Agents Fine-Tune (QLoRA Training & Dataset Pipeline)

> **Serving, Routing & Evaluation Repo:** https://github.com/UofS-Jinhua/multi-agent-system  
> **Technical Report (PDF):** [A Local Multi-Agent LLM System: Specialist Routing, Memory Retrieval, CoT Distillation, and a Federated LoRA Roadmap](https://github.com/UofS-Jinhua/multi-agent-system/blob/main/paper/Multi_agent_system.pdf)

Dataset preparation and 4-bit QLoRA fine-tuning pipeline (built with [Unsloth](https://github.com/unslothai/unsloth), `trl.SFTTrainer`, and PEFT) for our local-first multi-agent QA system. Covers a 4B domain classifier (`Qwen/Qwen3-4B-Instruct-2507`) and 8B domain specialists (`Qwen/Qwen3-8B` for Math and Physics), supporting both merged `Q4_K_M` GGUF export for `llama.cpp` and standalone PEFT LoRA adapter export.

## Project Structure

```text
Agents_Fine-Tune/
├── Datasets/                      # Training and test JSONL datasets + download scripts
│   ├── get_datasets.py            # Fetches GSM8K (Math), CAMEL-AI (Physics), Alpaca (General)
│   ├── get_datasets_classifier.py # Builds balanced 6,000-sample 3-class classifier set
│   ├── classifier_data.jsonl      # 6,000 train examples (2,000 per domain)
│   ├── math_data.jsonl            # 5,000 GSM8K train examples
│   ├── physics_data.jsonl         # 5,000 CAMEL-AI Physics train examples
│   ├── general_data.jsonl         # 5,000 filtered Stanford Alpaca train examples
│   └── Test_Datasets/             # 100-item held-out test sets + 300-item classifier test set
├── Training/
│   ├── train_classifier.py        # QLoRA fine-tuning for Qwen3-4B classifier -> GGUF
│   ├── train_math.py              # QLoRA fine-tuning for Qwen3-8B Math expert -> GGUF
│   ├── train_math_lora.py         # QLoRA fine-tuning saving standalone PEFT LoRA (167 MB)
│   └── train_physics.py           # QLoRA fine-tuning for Qwen3-8B Physics expert -> GGUF
├── SetUP/
│   ├── setup_env.sh               # Environment setup helper
│   └── patch_torchao.py           # Compatibility patch for torchao / Unsloth
└── requirements.txt
```

## Setup

1. **Install dependencies** (recommended inside a Python virtual environment with CUDA):

   ```bash
   pip install -r requirements.txt
   ```

   See `SetUP/setup_env.sh` and `SetUP/patch_torchao.py` if you run into Unsloth / `torchao` environment compatibility issues.

2. **Prepare datasets** (optional — preprocessed JSONL files are already included under `Datasets/`):

   ```bash
   python Datasets/get_datasets.py
   python Datasets/get_datasets_classifier.py
   ```

## Training & Export

All scripts use 4-bit QLoRA (`r = 16`, `lora_alpha = 16`, dropout `0`, AdamW 8-bit, lr `2e-4`, 1 epoch, effective batch size `32` with sequence packing). Note: check `CUDA_VISIBLE_DEVICES` at the top of each script before running on your GPU setup.

1. **Classifier (`Qwen/Qwen3-4B-Instruct-2507`, `max_seq_length = 2048`):**

   ```bash
   python Training/train_classifier.py
   ```

   Exports a merged 4-bit `q4_k_m` GGUF checkpoint (`~2.4 GB`). Reached **100%** accuracy on Math and Physics (**94.33%** overall on the 300-question test set; 0 JSON parse errors).

2. **Math & Physics Specialists (`Qwen/Qwen3-8B`, `max_seq_length = 4096`):**

   ```bash
   python Training/train_math.py
   python Training/train_physics.py
   ```

   Exports merged `q4_k_m` GGUF checkpoints (`~4.7 GB` each).  
   *Empirical takeaway:* Fine-tuning `Qwen3-8B` directly on short non-CoT targets eliminated runaway `<think>` truncations (`5% → 0%` in Math, `18% → 0%` in Physics), but erased `<think>` reasoning and dropped GSM8K exact match from **95% to 83%**. See `Distillation/` in [`multi-agent-system`](https://github.com/UofS-Jinhua/multi-agent-system) and the [Technical Report](https://github.com/UofS-Jinhua/multi-agent-system/blob/main/paper/Multi_agent_system.pdf) for our follow-up CoT rejection-sampling distillation pipeline.

3. **Standalone LoRA Adapter Export (PEFT):**

   ```bash
   python Training/train_math_lora.py
   ```

   Saves only the PEFT adapter (`LORA_MODEL/math_lora`, **167 MB** vs. **4.7 GB** for a full merged GGUF, `~28×` smaller) to support future modular/federated LoRA serving.

## License

The source code in this repository is licensed under the [MIT License](LICENSE).
Bundled and derived datasets remain subject to their respective upstream licenses:
- `openai/gsm8k` (Math): MIT License
- `camel-ai/physics` (Physics): CC BY-NC 4.0
- `tatsu-lab/alpaca` (General): CC BY-NC 4.0
