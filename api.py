import asyncio
import json
import os
import re
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import httpx
import psutil
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ASSETS_DIR = BASE_DIR / "assets"

# ---------------------------------------------------------------------------
# Runtime Configuration (override via environment variables as needed)
# ---------------------------------------------------------------------------
INFERENCE_BACKEND = os.getenv("INFERENCE_BACKEND", "auto").lower()  # auto | llama_server | transformers
LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen4-35B-A3B")
GGUF_QUANT_LABEL = os.getenv("GGUF_QUANT_LABEL", "Qwen4-35B-A3B (UD-IQ4_XS)")
ENABLE_TRANSFORMERS_FALLBACK = os.getenv("ENABLE_TRANSFORMERS_FALLBACK", "0") == "1"
TRANSFORMERS_FALLBACK_MODEL = os.getenv("TRANSFORMERS_FALLBACK_MODEL", MODEL_ID)

tokenizer: Any = None
model: Any = None
active_backend: str = "llama_server"
loaded_model_name: str = GGUF_QUANT_LABEL


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]
    max_tokens: int = Field(default=2048, ge=64, le=32768)
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.05, le=1.0)
    reasoning_effort: str = Field(default="low")  # off | low | medium | high
    system_message: str = (
        "You are an expert Computer Engineering AI Tutor. Explain concepts clearly "
        "with step-by-step derivations, clean code examples, and LaTeX equations."
    )


def _query_nvidia_smi() -> Optional[Dict[str, Any]]:
    """Query system-wide GPU stats via nvidia-smi so external engines (llama.cpp/Strata) are tracked."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=True,
        )
        line = result.stdout.strip().splitlines()[0]
        name, used_mib, total_mib, util, temp = [part.strip() for part in line.split(",")]
        return {
            "gpu_name": name,
            "vram_gb": round(float(used_mib) / 1024.0, 2),
            "total_gb": round(float(total_mib) / 1024.0, 2),
            "gpu_util": int(float(util)),
            "gpu_temp_c": int(float(temp)),
        }
    except Exception:
        return None


async def _probe_llama_server() -> Tuple[bool, Optional[str]]:
    """Check whether the local llama.cpp / Strata OpenAI-compatible server is reachable."""
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            resp = await client.get(f"{LLAMA_SERVER_URL}/v1/models")
            if resp.status_code == 200:
                data = resp.json()
                models = data.get("data") or []
                if models and isinstance(models, list):
                    return True, models[0].get("id") or GGUF_QUANT_LABEL
                return True, GGUF_QUANT_LABEL
            health = await client.get(f"{LLAMA_SERVER_URL}/health")
            return health.status_code == 200, GGUF_QUANT_LABEL
    except Exception:
        return False, None


def _load_transformers_model() -> None:
    """Load Qwen4-35B-A3B (or configured HF model) using 4-bit NF4 + hybrid CPU/GPU offload."""
    global tokenizer, model, active_backend, loaded_model_name
    from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig

    target_model = TRANSFORMERS_FALLBACK_MODEL
    print(f"Initializing Transformers hybrid offload for {target_model}...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    config = AutoConfig.from_pretrained(target_model, trust_remote_code=True)
    model_type = getattr(config, "model_type", "")

    tokenizer = AutoTokenizer.from_pretrained(target_model, trust_remote_code=True)

    load_kwargs: Dict[str, Any] = {
        "quantization_config": bnb_config,
        "device_map": "auto",
        "max_memory": {0: "14GiB", "cpu": "28GiB"},
        "trust_remote_code": True,
    }

    if "qwen4" in model_type.lower():
        try:
            from transformers import AutoModelForMultimodalLM

            model = AutoModelForMultimodalLM.from_pretrained(target_model, **load_kwargs)
        except Exception:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(target_model, **load_kwargs)
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(target_model, **load_kwargs)

    active_backend = "transformers"
    loaded_model_name = f"{target_model} (4-bit Hybrid)"
    print(f"Transformers model loaded: {loaded_model_name}")


@asynccontextmanager
async def lifespan(_: FastAPI):
    global active_backend, loaded_model_name
    if INFERENCE_BACKEND == "transformers":
        try:
            _load_transformers_model()
        except Exception as exc:
            print(f"Failed to load Transformers model: {exc}")
    else:
        online, remote_name = await _probe_llama_server()
        if online:
            active_backend = "llama_server"
            loaded_model_name = remote_name or GGUF_QUANT_LABEL
            print(f"Connected to local llama.cpp/Strata server at {LLAMA_SERVER_URL} ({loaded_model_name})")
        elif INFERENCE_BACKEND == "auto" and ENABLE_TRANSFORMERS_FALLBACK:
            try:
                _load_transformers_model()
            except Exception as exc:
                print(f"Transformers fallback failed: {exc}")
        else:
            active_backend = "llama_server"
            loaded_model_name = GGUF_QUANT_LABEL
            print(
                f"llama-server not detected at {LLAMA_SERVER_URL} yet. "
                "Run .\\start_llama_server.ps1 to start Qwen4-35B-A3B hybrid offload."
            )
    yield


app = FastAPI(
    title="ESP AI Tutor API",
    description="Local Hybrid-Offload AI Engineering Tutor powered by Qwen4-35B-A3B",
    version="2.0.0",
    lifespan=lifespan,
)

if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def split_thinking(text: str, explicit_thinking: str = "") -> Tuple[str, str]:
    """Separate <think>...</think> reasoning blocks from the final tutor response."""
    thinking_parts: List[str] = []
    if explicit_thinking:
        thinking_parts.append(explicit_thinking.strip())

    def _collect(match: re.Match[str]) -> str:
        content = match.group(1).strip()
        if content:
            thinking_parts.append(content)
        return ""

    cleaned = re.sub(r"<think>(.*?)</think>", _collect, text, flags=re.DOTALL).strip()
    # Handle unclosed <think> if max_tokens cut off mid-thought
    if "<think>" in cleaned and "</think>" not in cleaned:
        before, after = cleaned.split("<think>", 1)
        if after.strip():
            thinking_parts.append(after.strip())
        cleaned = before.strip()

    return "\n\n".join(thinking_parts).strip(), cleaned


def _build_conversation(request: ChatRequest) -> List[Dict[str, str]]:
    conversation = [{"role": "system", "content": request.system_message}]
    for msg in request.messages:
        conversation.append({"role": msg.role, "content": msg.content})
    return conversation


def _llama_payload(request: ChatRequest, stream: bool) -> Dict[str, Any]:
    effort = request.reasoning_effort if request.reasoning_effort in {"off", "low", "medium", "high"} else "low"
    return {
        "model": loaded_model_name,
        "messages": _build_conversation(request),
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "stream": stream,
        "reasoning_effort": effort,
        "chat_template_kwargs": {"enable_thinking": effort != "off"},
    }


@app.get("/health")
async def health_check():
    llama_online, remote_name = await _probe_llama_server()
    if llama_online and active_backend == "llama_server":
        engine_ready = True
        model_label = remote_name or loaded_model_name
    elif active_backend == "transformers" and model is not None:
        engine_ready = True
        model_label = loaded_model_name
    else:
        engine_ready = False
        model_label = loaded_model_name

    return {
        "status": "ready" if engine_ready else "waiting_for_engine",
        "backend": active_backend,
        "model": model_label,
        "llama_server_url": LLAMA_SERVER_URL,
        "llama_server_online": llama_online,
    }


@app.get("/gpu-stats")
async def gpu_stats():
    vm = psutil.virtual_memory()
    ram_used_gb = round((vm.total - vm.available) / (1024 ** 3), 2)
    ram_total_gb = round(vm.total / (1024 ** 3), 2)

    smi = _query_nvidia_smi()
    if smi is not None:
        vram_gb = smi["vram_gb"]
        total_gb = smi["total_gb"]
        gpu_name = smi["gpu_name"]
        gpu_util = smi["gpu_util"]
        gpu_temp_c = smi["gpu_temp_c"]
    elif torch.cuda.is_available():
        vram_gb = round(torch.cuda.memory_reserved(0) / (1024 ** 3), 2)
        total_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        gpu_name = torch.cuda.get_device_name(0)
        gpu_util = 0
        gpu_temp_c = 0
    else:
        vram_gb = 0.0
        total_gb = 0.0
        gpu_name = "CPU Only"
        gpu_util = 0
        gpu_temp_c = 0

    llama_online, remote_name = await _probe_llama_server()
    return {
        "vram_gb": vram_gb,
        "total_gb": total_gb,
        "gpu_name": gpu_name,
        "gpu_util": gpu_util,
        "gpu_temp_c": gpu_temp_c,
        "ram_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "backend": active_backend,
        "engine_online": llama_online if active_backend == "llama_server" else (model is not None),
        "model": remote_name or loaded_model_name,
    }


def _generate_transformers_sync(request: ChatRequest) -> Tuple[str, str, float]:
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Transformers model not loaded.")

    conversation = _build_conversation(request)
    template_kwargs: Dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if request.reasoning_effort in {"off", "low", "medium", "high"}:
        template_kwargs["reasoning_effort"] = request.reasoning_effort

    try:
        prompt_text = tokenizer.apply_chat_template(conversation, **template_kwargs)
    except TypeError:
        template_kwargs.pop("reasoning_effort", None)
        prompt_text = tokenizer.apply_chat_template(conversation, **template_kwargs)

    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=request.max_tokens,
            temperature=max(request.temperature, 1e-5) if request.temperature > 0 else 1.0,
            top_p=request.top_p,
            do_sample=request.temperature > 0,
        )
    elapsed = max(time.perf_counter() - t0, 1e-4)
    new_tokens = outputs[0][input_len:]
    tok_per_sec = round(len(new_tokens) / elapsed, 1)
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    thinking, reply = split_thinking(decoded)
    return thinking, reply, tok_per_sec


@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    if active_backend == "transformers" and model is not None:
        thinking, reply, tok_per_sec = await asyncio.to_thread(_generate_transformers_sync, request)
        return {
            "response": reply,
            "thinking": thinking,
            "stats": {"tok_per_sec": tok_per_sec, "backend": "transformers"},
        }

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.post(
                f"{LLAMA_SERVER_URL}/v1/chat/completions",
                json=_llama_payload(request, stream=False),
            )
            if resp.status_code >= 400:
                raise HTTPException(status_code=resp.status_code, detail=resp.text)
            data = resp.json()
    except httpx.ConnectError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Cannot reach local Qwen4-35B-A3B engine at {LLAMA_SERVER_URL}. "
                "Start it with .\\start_llama_server.ps1 (or set INFERENCE_BACKEND=transformers)."
            ),
        ) from exc

    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    raw_content = message.get("content") or ""
    explicit_thinking = message.get("reasoning_content") or ""
    thinking, reply = split_thinking(raw_content, explicit_thinking)

    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    elapsed = max(time.perf_counter() - t0, 1e-4)
    tok_per_sec = timings.get("predicted_per_second")
    if tok_per_sec is None and usage.get("completion_tokens"):
        tok_per_sec = round(float(usage["completion_tokens"]) / elapsed, 1)

    return {
        "response": reply,
        "thinking": thinking,
        "stats": {
            "tok_per_sec": round(float(tok_per_sec), 1) if tok_per_sec is not None else None,
            "completion_tokens": usage.get("completion_tokens"),
            "backend": "llama_server",
        },
    }


def _sse_event(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _stream_llama_server(request: ChatRequest) -> AsyncGenerator[str, None]:
    t0 = time.perf_counter()
    token_chunks = 0
    in_think_tag = False
    tag_buffer = ""
    reported_tps: Optional[float] = None

    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            async with client.stream(
                "POST",
                f"{LLAMA_SERVER_URL}/v1/chat/completions",
                json=_llama_payload(request, stream=True),
            ) as resp:
                if resp.status_code >= 400:
                    err_body = (await resp.aread()).decode("utf-8", errors="replace")
                    yield _sse_event({"type": "error", "detail": err_body or f"HTTP {resp.status_code}"})
                    return

                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break

                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    if "timings" in chunk and chunk["timings"].get("predicted_per_second"):
                        reported_tps = round(float(chunk["timings"]["predicted_per_second"]), 1)

                    choice = (chunk.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}

                    reasoning_delta = delta.get("reasoning_content")
                    if reasoning_delta:
                        token_chunks += 1
                        yield _sse_event({"type": "thinking", "delta": reasoning_delta})

                    content_delta = delta.get("content")
                    if content_delta:
                        token_chunks += 1
                        text = tag_buffer + content_delta
                        tag_buffer = ""

                        while text:
                            if not in_think_tag:
                                idx = text.find("<think>")
                                if idx != -1:
                                    if idx > 0:
                                        yield _sse_event({"type": "content", "delta": text[:idx]})
                                    in_think_tag = True
                                    text = text[idx + len("<think>"):]
                                elif text.endswith("<") or any(text.endswith("<think>"[:k]) for k in range(1, 7)):
                                    # Hold partial tag across chunk boundary
                                    for k in range(6, 0, -1):
                                        if text.endswith("<think>"[:k]):
                                            tag_buffer = text[-k:]
                                            text = text[:-k]
                                            break
                                    if text:
                                        yield _sse_event({"type": "content", "delta": text})
                                    text = ""
                                else:
                                    yield _sse_event({"type": "content", "delta": text})
                                    text = ""
                            else:
                                idx = text.find("</think>")
                                if idx != -1:
                                    if idx > 0:
                                        yield _sse_event({"type": "thinking", "delta": text[:idx]})
                                    in_think_tag = False
                                    text = text[idx + len("</think>"):]
                                elif text.endswith("<") or any(text.endswith("</think>"[:k]) for k in range(1, 8)):
                                    for k in range(7, 0, -1):
                                        if text.endswith("</think>"[:k]):
                                            tag_buffer = text[-k:]
                                            text = text[:-k]
                                            break
                                    if text:
                                        yield _sse_event({"type": "thinking", "delta": text})
                                    text = ""
                                else:
                                    yield _sse_event({"type": "thinking", "delta": text})
                                    text = ""

        if tag_buffer:
            yield _sse_event({"type": "thinking" if in_think_tag else "content", "delta": tag_buffer})

        elapsed = max(time.perf_counter() - t0, 1e-4)
        final_tps = reported_tps if reported_tps is not None else round(token_chunks / elapsed, 1)
        yield _sse_event({"type": "done", "tok_per_sec": final_tps, "elapsed_s": round(elapsed, 2)})

    except httpx.ConnectError:
        yield _sse_event(
            {
                "type": "error",
                "detail": (
                    f"Cannot connect to local llama-server at {LLAMA_SERVER_URL}. "
                    "Launch Qwen4-35B-A3B via .\\start_llama_server.ps1 first."
                ),
            }
        )
    except Exception as exc:
        yield _sse_event({"type": "error", "detail": str(exc)})


async def _stream_transformers(request: ChatRequest) -> AsyncGenerator[str, None]:
    from transformers import TextIteratorStreamer

    if model is None or tokenizer is None:
        yield _sse_event({"type": "error", "detail": "Transformers model is not loaded."})
        return

    conversation = _build_conversation(request)
    try:
        prompt_text = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=request.reasoning_effort,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )

    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    gen_kwargs = {
        **inputs,
        "streamer": streamer,
        "max_new_tokens": request.max_tokens,
        "temperature": max(request.temperature, 1e-5) if request.temperature > 0 else 1.0,
        "top_p": request.top_p,
        "do_sample": request.temperature > 0,
    }

    thread = Thread(target=model.generate, kwargs=gen_kwargs, daemon=True)
    thread.start()

    t0 = time.perf_counter()
    chunks = 0
    in_think = False

    for piece in streamer:
        chunks += 1
        if "<think>" in piece:
            in_think = True
            piece = piece.replace("<think>", "")
        if "</think>" in piece:
            before, after = piece.split("</think>", 1)
            if before:
                yield _sse_event({"type": "thinking", "delta": before})
            in_think = False
            if after:
                yield _sse_event({"type": "content", "delta": after})
            continue
        if piece:
            yield _sse_event({"type": "thinking" if in_think else "content", "delta": piece})
        await asyncio.sleep(0)

    elapsed = max(time.perf_counter() - t0, 1e-4)
    yield _sse_event({"type": "done", "tok_per_sec": round(chunks / elapsed, 1), "elapsed_s": round(elapsed, 2)})


@app.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest):
    generator = (
        _stream_transformers(request)
        if active_backend == "transformers" and model is not None
        else _stream_llama_server(request)
    )
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/", response_class=HTMLResponse)
def get_ui():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend assets missing in static/index.html")
    return FileResponse(str(index_file))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
