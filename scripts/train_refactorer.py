from unsloth import FastLanguageModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

# 1. Load a Code-Specialized Model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3-8b-bnb-4bit", # Or DeepSeek-Coder-V2
    max_seq_length = 4096,
    load_in_4bit = True,
)

# 2. Add LoRA Adapters
model = FastLanguageModel.get_peft_model(
    model,
    r = 32, # High rank for structural code logic
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 32,
    lora_dropout = 0,
)

# 3. Prompt Template for Code Translation
prompt_style = """System: You are an expert software engineer specializing in legacy code migration. 
Translate the following legacy code into modern, idiomatic Python 3.12. Ensure type safety and performance"""