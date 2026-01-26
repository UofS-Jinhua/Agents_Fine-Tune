# Agent Training Project

This project contains the training pipeline for a multi-agent system consisting of a routing Classifier and specialized Expert Agents (Math, Physics). The models are fine-tuned using [Unsloth](https://github.com/unslothai/unsloth) on the Qwen model family.

## Project Structure

```
agent_train/
├── Datasets/               # Training and Testing data
│   ├── classifier_data.jsonl
│   ├── math_data.jsonl
│   ├── physics_data.jsonl
│   ├── general_data.jsonl
│   ├── get_datasets.py     # Script to generate training data
│   └── Test_Datasets/      # Testing data and scripts
│       ├── get_test_datasets.py # Script to generate test data
│       ├── classifier_test.jsonl
│       ├── math_test.jsonl
│       ├── physics_test.jsonl
│       └── general_test.jsonl
├── Training/               # Training scripts
│   ├── train_classifier.py # Trains the router
│   ├── train_math.py       # Trains the math expert
│   ├── train_physics.py    # Trains the physics expert
│   ├── checkpoints/        # Saved LoRA adapters
│   ├── GGUF_MODEL/         # Exported GGUF models
│   └── outputs/            # Quantized q4_k_m GGUF models
└── requirements.txt        # Python dependencies
```

## Setup

1. **Install Dependencies**
   It is recommended to use a virtual environment.

   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare Data**
   Ensure your datasets are in the `Datasets/` directory. The scripts expect `.jsonl` files with the specific `messages` format (User/Assistant roles).

## Training

### 1. Train the Classifier Agent

The classifier is responsible for routing user queries to the correct domain (MATH, PHYSICS, or GENERAL).

```bash
python Training/train_classifier.py
```

- **Base Model**: Qwen/Qwen3-4B-Instruct
- **Output**: Classifies input as `MATH`, `PHYSICS`, or `GENERAL`.

### 2. Train the Math Expert

Specialized in solving mathematics problems.

```bash
python Training/train_math.py
```

- **Base Model**: Qwen/Qwen3-8B
- **Features**: Trained on detailed step-by-step math solutions.

### 3. Train the Physics Expert

Specialized in solving physics problems.

```bash
python Training/train_physics.py
```

- **Base Model**: Qwen/Qwen3-8B

## Model Export

The training scripts automatically export the fine-tuned models to GGUF format (Quantized 4-bit) at the end of the training process.

- Locations: `Training/GGUF_MODEL/` or `Training/*_model_gguf/` directories.

## Configuration

You can adjust training hyperparameters (Batch size, Learning rate, Max sequence length) directly in the configuration section at the top of each script:

```python
# --- Configuration ---
MODEL_NAME = "Qwen/Qwen3-8B"
MAX_SEQ_LENGTH = 4096
DTYPE = None
LOAD_IN_4BIT = True
```
