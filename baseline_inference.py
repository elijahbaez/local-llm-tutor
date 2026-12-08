import argparse
import os
import time
import httpx
import torch
from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen4-35B-A3B"
LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")


def load_transformers_model():
    """Load Qwen4-35B-A3B with 4-bit NF4 quantization and 16GB VRAM + 32GB RAM hybrid offload."""
    print(f"Loading tokenizer for {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    print(f"Loading {MODEL_ID} with 4-bit NF4 + hybrid CPU/GPU offload...")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    load_kwargs = {
        "device_map": "auto",
        "max_memory": {0: "14GiB", "cpu": "28GiB"},
        "quantization_config": quantization_config,
        "trust_remote_code": True,
    }

    if "qwen4" in getattr(config, "model_type", "").lower():
        try:
            from transformers import AutoModelForMultimodalLM
            model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, **load_kwargs)
        except Exception:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)

    return tokenizer, model


def generate_via_transformers(prompt: str, tokenizer, model) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful Computer Engineering AI Tutor."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.6)
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def generate_via_llama_server(prompt: str) -> str:
    payload = {
        "model": "Qwen4-35B-A3B",
        "messages": [
            {"role": "system", "content": "You are a helpful Computer Engineering AI Tutor."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 512,
        "temperature": 0.6,
        "reasoning_effort": "low",
    }
    with httpx.Client(timeout=180.0) as client:
        resp = client.post(f"{LLAMA_SERVER_URL}/v1/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def llama_server_available() -> bool:
    try:
        with httpx.Client(timeout=1.0) as client:
            return client.get(f"{LLAMA_SERVER_URL}/v1/models").status_code == 200
    except Exception:
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Qwen4-35B-A3B locally")
    parser.add_argument("--backend", choices=["auto", "llama_server", "transformers"], default="auto")
    args = parser.parse_args()

    use_llama = args.backend == "llama_server" or (args.backend == "auto" and llama_server_available())
    tokenizer, model = (None, None) if use_llama else load_transformers_model()

    print(f"\n--- RUNNING QWEN4-35B-A3B BENCHMARKS ({'llama-server' if use_llama else 'transformers'}) ---")
    with open("benchmark_prompts.txt", "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]

    for i, prompt in enumerate(prompts, start=1):
        print(f"\n[Test {i}] Prompt: {prompt}")
        print("-" * 50)
        t0 = time.perf_counter()
        reply = generate_via_llama_server(prompt) if use_llama else generate_via_transformers(prompt, tokenizer, model)
        print(reply)
        print(f"\n(Elapsed: {time.perf_counter() - t0:.2f}s)")
        print("-" * 50)
