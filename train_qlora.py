import os
import torch
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# Upgraded to Qwen4-35B-A3B (requires transformers>=5.26.0 for qwen4_moe)
MODEL_ID = "Qwen/Qwen4-35B-A3B"
OUTPUT_DIR = "./qwen4-tutor-lora"


def format_instruction(example):
    """Formats our JSONL data into a single training string."""
    return f"Instruction: {example['instruction']}\n\nConcept: {example['output']}"


def main():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading dataset...")
    if not os.path.exists("training_data.jsonl"):
        raise FileNotFoundError("training_data.jsonl not found. Run Phase 1 scripts first.")

    dataset = load_dataset("json", data_files="training_data.jsonl", split="train")

    print("Configuring 4-bit NF4 QLoRA Quantization (16GB VRAM + 32GB RAM Hybrid)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    print(f"Loading base model {MODEL_ID}...")
    config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    load_kwargs = {
        "quantization_config": bnb_config,
        "device_map": "auto",
        "max_memory": {0: "14GiB", "cpu": "28GiB"},
        "trust_remote_code": True,
    }
    if "qwen4" in getattr(config, "model_type", "").lower():
        try:
            from transformers import AutoModelForMultimodalLM
            model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, **load_kwargs)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)

    # Prepare model for training (freezes base weights, casts LayerNorms to fp32)
    model = prepare_model_for_kbit_training(model)

    print("Injecting LoRA Adapters...")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("Setting up Trainer...")
    # Optimized for 16GB RTX 5070 Ti + 32GB RAM
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        max_steps=200,
        optim="paged_adamw_8bit",
        save_strategy="steps",
        save_steps=50,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        formatting_func=lambda example: (
            [format_instruction(ex) for ex in example]
            if isinstance(example, list)
            else [format_instruction(example)]
        ),
        max_seq_length=512,
        tokenizer=tokenizer,
        args=training_args,
    )

    print("Starting Training! (Uncomment trainer.train() to run locally)")
    # trainer.train()

    print(f"Saving final adapter weights to {OUTPUT_DIR}...")
    # trainer.model.save_pretrained(OUTPUT_DIR)
    # tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done!")


if __name__ == "__main__":
    main()
