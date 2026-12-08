import os
import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen4-35B-A3B"
ADAPTER_DIR = "./qwen4-tutor-lora"
MERGED_DIR = "./qwen4-tutor-merged"


def merge():
    if not os.path.exists(ADAPTER_DIR):
        print(f"Skipping merge: {ADAPTER_DIR} not found. (Run Phase 3 training first)")
        return

    print("Loading base model to CPU memory (avoids 16GB VRAM overflow during merge)...")
    config = AutoConfig.from_pretrained(BASE_MODEL, trust_remote_code=True)
    load_kwargs = {
        "torch_dtype": torch.bfloat16,
        "device_map": "cpu",
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    if "qwen4" in getattr(config, "model_type", "").lower():
        try:
            from transformers import AutoModelForMultimodalLM
            base_model = AutoModelForMultimodalLM.from_pretrained(BASE_MODEL, **load_kwargs)
        except Exception:
            base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **load_kwargs)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **load_kwargs)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    print("Loading LoRA adapters...")
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)

    print("Merging weights...")
    model = model.merge_and_unload()

    print(f"Saving merged model to {MERGED_DIR}...")
    model.save_pretrained(MERGED_DIR)
    tokenizer.save_pretrained(MERGED_DIR)
    print("Merge complete!")


if __name__ == "__main__":
    # Uncomment to actually run the merge (requires successful training output)
    # merge()
    print(f"Simulation: Merged model would be saved to {MERGED_DIR}")
