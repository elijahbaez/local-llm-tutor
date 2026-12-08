# Local AI Engineering Tutor & API Backend (`Qwen4-35B-A3B`)

An end-to-end local Machine Learning pipeline and full-stack AI Engineering Tutor workstation powered by **Qwen4-35B-A3B** (Mixture-of-Experts with ~3.8B active parameters per token, hybrid Gated DeltaNet + Sparse Attention, and Per-Layer N-gram Embeddings). Built to run completely locally on an **NVIDIA RTX 5070 Ti (16GB VRAM) + 32GB System RAM** using **Hybrid Offload**.

## 📸 Project Showcase

### Dark-Mode Engineering Workstation UI
A full dark-mode workstation UI (`static/index.html`, `static/styles.css`, `static/app.js`) featuring streaming SSE responses, collapsible Qwen4 Thinking/Reasoning traces, live MathJax LaTeX rendering, syntax-highlighted code blocks with copy buttons, persona presets, and real-time VRAM + System RAM + tok/s telemetry.

<img width="100%" alt="Inference UI" src="assets/mainUI.png" />

### FastAPI Swagger Documentation
Wrapped in an async FastAPI REST & SSE API (`api.py`) exposing `/chat`, `/chat/stream`, `/gpu-stats`, and `/health`, with OpenAPI documentation at `/docs`.

<img width="100%" alt="Swagger UI" src="assets/swaggerUI.png" />

### Local Hybrid-Offload Inference Server
<img width="100%" alt="CUDA Terminal Output" src="assets/terminal.png" />

## 🚀 Key Features

- **Qwen4-35B-A3B Hybrid Offload:** Keeps the core model trunk and hot attention/shared layers in **16GB VRAM** while offloading the 20.5B Per-Layer N-gram Embedding (PLE/Engram) table and cold MoE experts to **32GB System RAM / NVMe mmap** (`UD-IQ4_XS` or `Q4_K_M`).
- **Dual Local Backends:**
  - **Primary (`llama.cpp` / Strata OpenAI-compatible server):** Fast local GGUF hybrid-offload inference via `start_llama_server.ps1` with `--flash-attn on`, `-ot per_layer_token_embd=CPU`, and `-ncmoe` expert spilling.
  - **Fallback (`transformers`):** 4-bit NF4 `bitsandbytes` + `device_map="auto"` (`INFERENCE_BACKEND=transformers`, requires `transformers>=5.26.0` for `qwen4_moe`).
- **Streaming & Reasoning Effort Controls:** Real-time `/chat/stream` Server-Sent Events with selectable Qwen4 `reasoning_effort` (`off`, `low`, `medium`, `high`) and collapsible `<think>` traces.
- **Hardware Telemetry:** `/gpu-stats` reports live NVIDIA GPU VRAM, utilization, temperature, and System RAM allocation.
- **Data & Fine-Tuning Pipeline:** Scripts to extract textbook PDFs (`extract_pdfs.py`), generate instruction datasets (`prepare_dataset.py`), benchmark (`baseline_inference.py`), and run 4-bit QLoRA (`train_qlora.py`, `merge_model.py`).

## 📁 Project Structure

- `api.py` — Async FastAPI backend (`/`, `/chat`, `/chat/stream`, `/gpu-stats`, `/health`)
- `static/` — Dark-mode workstation frontend (`index.html`, `styles.css`, `app.js`)
- `start_llama_server.ps1` — Windows PowerShell launcher for `llama-server` Qwen4-35B-A3B hybrid offload
- `baseline_inference.py` — Benchmark runner supporting both `llama-server` and 4-bit `transformers`
- `train_qlora.py` & `merge_model.py` — 4-bit NF4 QLoRA fine-tuning and adapter merge scripts for `Qwen/Qwen4-35B-A3B`
- `extract_pdfs.py` & `prepare_dataset.py` — Textbook PDF ingestion and Alpaca JSONL dataset builder

## 🛠️ Tech Stack

- **Model:** `Qwen/Qwen4-35B-A3B` (`unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS`)
- **Inference Engine:** `llama.cpp` (`llama-server`) / Hugging Face `transformers` + `bitsandbytes` + PyTorch CUDA 13.0
- **Backend API:** FastAPI, Uvicorn, HTTPX, Pydantic, `psutil`
- **Frontend:** Dark-mode HTML5, CSS3, Vanilla JS, Marked.js, Highlight.js, MathJax v3
- **Hardware:** NVIDIA RTX 5070 Ti (16GB VRAM) + 32GB System RAM

## ⚙️ How to Run Locally

### 1. Environment Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Install `llama.cpp` with CUDA support (recommended for `UD-IQ4_XS` / `Q4_K_M` Hybrid Offload):
```powershell
winget install llama.cpp
```

### 2. Start the Local Qwen4-35B-A3B Engine (Terminal 1)
```powershell
.\start_llama_server.ps1
# Or specify Q4_K_M / custom MoE offload layers:
# .\start_llama_server.ps1 -Quant Q4_K_M -OffloadMoeLayers 30
```

### 3. Start the FastAPI Tutor Workstation (Terminal 2)
```powershell
.\venv\Scripts\uvicorn.exe api:app --reload
```
*(Optional: to run directly with Hugging Face Transformers 4-bit hybrid offload instead of `llama-server`, upgrade `transformers>=5.26.0` and set `INFERENCE_BACKEND=transformers`.)*

### 4. Access the Tutor
- **Workstation UI:** `http://127.0.0.1:8000/`
- **API Documentation:** `http://127.0.0.1:8000/docs`
