const PERSONAS = {
    general:
        "You are an expert Computer Engineering AI Tutor. Explain concepts clearly with step-by-step derivations, clean code examples, and LaTeX equations.",
    arch:
        "You are a Computer Architecture Professor specializing in RISC-V/MIPS pipelining, branch prediction, cache coherence, and memory hierarchies. Use timing diagrams and quantitative CPI derivations.",
    dsa:
        "You are an Algorithms & Data Structures Tutor. Provide rigorous Big-O/Theta/Omega proofs, recurrence relations, edge-case analysis, and clean modern C++20/Python implementations.",
    digital:
        "You are a Digital Logic & VLSI Design Tutor. Derive Boolean expressions, Karnaugh maps, timing slack equations, and synthesizable Verilog/SystemVerilog examples.",
    os:
        "You are an Operating Systems & Concurrency Tutor. Explain virtual memory paging, CPU scheduling, deadlocks, mutexes/semaphores, and POSIX threads with precision."
};

const state = {
    history: [],
    reasoningEffort: "low",
    abortController: null,
    isStreaming: false
};

// Elements
const els = {
    sidebar: document.getElementById("sidebar"),
    menuToggle: document.getElementById("menu-toggle"),
    personaSelect: document.getElementById("persona-select"),
    sysMsg: document.getElementById("sys-msg"),
    maxTokens: document.getElementById("max-tokens"),
    maxTokensVal: document.getElementById("max-tokens-val"),
    temperature: document.getElementById("temperature"),
    tempVal: document.getElementById("temp-val"),
    effortBadge: document.getElementById("effort-badge"),
    reasoningBtns: document.querySelectorAll(".seg-btn"),
    chatBox: document.getElementById("chat-box"),
    welcomeHero: document.getElementById("welcome-hero"),
    prompt: document.getElementById("prompt"),
    sendBtn: document.getElementById("send-btn"),
    stopBtn: document.getElementById("stop-btn"),
    resetBtn: document.getElementById("reset-btn"),
    exportBtn: document.getElementById("export-btn"),
    curlModalBtn: document.getElementById("curl-modal-btn"),
    curlModal: document.getElementById("curl-modal"),
    closeCurlModal: document.getElementById("close-curl-modal"),
    curlBox: document.getElementById("curl-box"),
    copyCurlBtn: document.getElementById("copy-curl-btn"),
    vramLabel: document.getElementById("vram-label"),
    vramFill: document.getElementById("vram-fill"),
    ramLabel: document.getElementById("ram-label"),
    ramFill: document.getElementById("ram-fill"),
    tpsVal: document.getElementById("tps-val"),
    modelName: document.getElementById("model-name"),
    statusDot: document.getElementById("status-dot"),
    engineBanner: document.getElementById("engine-banner"),
    recheckBtn: document.getElementById("recheck-btn"),
    gpuMetaHint: document.getElementById("gpu-meta-hint")
};

// Configure Marked with Highlight.js
if (window.marked) {
    marked.setOptions({
        gfm: true,
        breaks: true
    });
}

function escapeHtml(str) {
    return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
}

function renderMarkdownWithCode(rawText) {
    const html = window.marked ? marked.parse(rawText) : escapeHtml(rawText);
    const wrapper = document.createElement("div");
    wrapper.innerHTML = html;

    wrapper.querySelectorAll("pre").forEach((pre) => {
        const code = pre.querySelector("code");
        const langClass = code ? Array.from(code.classList).find((c) => c.startsWith("language-")) : "";
        const lang = langClass ? langClass.replace("language-", "") : "code";

        if (code && window.hljs) {
            hljs.highlightElement(code);
        }

        const frame = document.createElement("div");
        frame.className = "code-frame";

        const bar = document.createElement("div");
        bar.className = "code-frame-bar";
        bar.innerHTML = `<span>${escapeHtml(lang)}</span>`;

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "copy-chip";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", async () => {
            await navigator.clipboard.writeText(code ? code.innerText : pre.innerText);
            copyBtn.textContent = "Copied!";
            setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
        });

        bar.appendChild(copyBtn);
        pre.parentNode.insertBefore(frame, pre);
        frame.appendChild(bar);
        frame.appendChild(pre);
    });

    return wrapper;
}

function typesetMath(targetEl) {
    if (window.MathJax && window.MathJax.typesetPromise) {
        MathJax.typesetPromise([targetEl]).catch(() => {});
    }
}

function buildCurlString() {
    const payload = {
        messages:
            state.history.length > 0
                ? state.history
                : [{ role: "user", content: "Explain Carry-Lookahead Adders." }],
        max_tokens: parseInt(els.maxTokens.value, 10),
        temperature: parseFloat(els.temperature.value),
        reasoning_effort: state.reasoningEffort,
        system_message: els.sysMsg.value
    };
    return `curl -X POST '${window.location.origin}/chat' \\\n  -H 'Content-Type: application/json' \\\n  -d '${JSON.stringify(payload, null, 2)}'`;
}

function createUserMessage(text) {
    const row = document.createElement("div");
    row.className = "msg-row user";
    const card = document.createElement("div");
    card.className = "msg-card";
    card.textContent = text;
    row.appendChild(card);
    els.chatBox.appendChild(row);
    scrollToBottom();
}

function createAssistantMessageShell() {
    const row = document.createElement("div");
    row.className = "msg-row ai";

    const card = document.createElement("div");
    card.className = "msg-card";

    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.innerHTML = `<span class="msg-author">Qwen4-35B-A3B</span>`;

    const actions = document.createElement("div");
    actions.className = "msg-actions";
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "mini-btn";
    copyBtn.textContent = "Copy";
    actions.appendChild(copyBtn);
    meta.appendChild(actions);

    const thinkingBox = document.createElement("details");
    thinkingBox.className = "thinking-box hidden";
    thinkingBox.innerHTML = `
        <summary>Thinking Process</summary>
        <div class="thinking-content"></div>
    `;

    const body = document.createElement("div");
    body.className = "msg-body";
    body.innerHTML = `
        <div class="typing-pulse">
            <span class="pulse-dot"></span>
            <span>Routing experts on local GPU + RAM...</span>
        </div>
    `;

    card.appendChild(meta);
    card.appendChild(thinkingBox);
    card.appendChild(body);
    row.appendChild(card);
    els.chatBox.appendChild(row);
    scrollToBottom();

    return {
        row,
        card,
        copyBtn,
        thinkingBox,
        thinkingContent: thinkingBox.querySelector(".thinking-content"),
        body
    };
}

function scrollToBottom() {
    els.chatBox.scrollTop = els.chatBox.scrollHeight;
}

async function sendPrompt(overrideText) {
    if (state.isStreaming) return;
    const text = (overrideText !== undefined ? overrideText : els.prompt.value).trim();
    if (!text) return;

    if (els.welcomeHero) {
        els.welcomeHero.classList.add("hidden");
    }

    createUserMessage(text);
    state.history.push({ role: "user", content: text });

    if (overrideText === undefined) {
        els.prompt.value = "";
        autoResizeTextarea();
    }

    const shell = createAssistantMessageShell();
    let fullThinking = "";
    let fullReply = "";
    let lastRender = 0;

    state.isStreaming = true;
    state.abortController = new AbortController();
    els.sendBtn.disabled = true;
    els.stopBtn.classList.remove("hidden");

    const finalizeMessage = () => {
        if (fullReply) {
            shell.body.innerHTML = "";
            shell.body.appendChild(renderMarkdownWithCode(fullReply));
            typesetMath(shell.body);
        }
        shell.copyBtn.onclick = async () => {
            await navigator.clipboard.writeText(fullReply);
            shell.copyBtn.textContent = "Copied!";
            setTimeout(() => (shell.copyBtn.textContent = "Copy"), 1500);
        };
    };

    try {
        const res = await fetch("/chat/stream", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            signal: state.abortController.signal,
            body: JSON.stringify({
                messages: state.history,
                max_tokens: parseInt(els.maxTokens.value, 10),
                temperature: parseFloat(els.temperature.value),
                reasoning_effort: state.reasoningEffort,
                system_message: els.sysMsg.value
            })
        });

        if (!res.ok) {
            throw new Error(`HTTP ${res.status}`);
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let sseBuffer = "";

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;

            sseBuffer += decoder.decode(value, { stream: true });
            const lines = sseBuffer.split("\n\n");
            sseBuffer = lines.pop() || "";

            for (const block of lines) {
                const dataLine = block.split("\n").find((l) => l.startsWith("data:"));
                if (!dataLine) continue;

                let evt;
                try {
                    evt = JSON.parse(dataLine.slice(5).trim());
                } catch {
                    continue;
                }

                if (evt.type === "thinking") {
                    fullThinking += evt.delta;
                    shell.thinkingBox.classList.remove("hidden");
                    shell.thinkingContent.textContent = fullThinking;
                    scrollToBottom();
                } else if (evt.type === "content") {
                    fullReply += evt.delta;
                    const now = performance.now();
                    if (now - lastRender > 60) {
                        shell.body.innerHTML = "";
                        shell.body.appendChild(renderMarkdownWithCode(fullReply));
                        lastRender = now;
                        scrollToBottom();
                    }
                } else if (evt.type === "done") {
                    if (evt.tok_per_sec) {
                        els.tpsVal.textContent = `${evt.tok_per_sec} tok/s`;
                    }
                } else if (evt.type === "error") {
                    shell.body.innerHTML = `<p style="color:#fda4af;">⚠️ ${escapeHtml(evt.detail || "Inference error")}</p>`;
                }
            }
        }

        if (fullReply) {
            finalizeMessage();
            state.history.push({ role: "assistant", content: fullReply });
        }
    } catch (err) {
        if (err.name === "AbortError") {
            if (fullReply) {
                finalizeMessage();
                state.history.push({ role: "assistant", content: fullReply });
            } else {
                shell.body.innerHTML = `<p style="color:#94a3b8;">Generation stopped.</p>`;
            }
        } else {
            shell.body.innerHTML = `<p style="color:#fda4af;">⚠️ Error connecting to local API (${escapeHtml(err.message)}).</p>`;
        }
    } finally {
        state.isStreaming = false;
        state.abortController = null;
        els.sendBtn.disabled = false;
        els.stopBtn.classList.add("hidden");
        fetchTelemetry();
        els.prompt.focus();
    }
}

async function fetchTelemetry() {
    try {
        const res = await fetch("/gpu-stats");
        const data = await res.json();

        if (data.total_gb > 0) {
            els.vramLabel.textContent = `${data.vram_gb} / ${data.total_gb} GB`;
            const pct = Math.min(100, (data.vram_gb / data.total_gb) * 100);
            els.vramFill.style.width = `${pct}%`;
            els.vramFill.style.backgroundColor =
                pct > 88 ? "#f43f5e" : pct > 70 ? "#f59e0b" : "#10b981";
        }

        if (data.ram_total_gb > 0) {
            els.ramLabel.textContent = `${data.ram_gb} / ${data.ram_total_gb} GB`;
            const ramPct = Math.min(100, (data.ram_gb / data.ram_total_gb) * 100);
            els.ramFill.style.width = `${ramPct}%`;
        }

        if (data.model) {
            els.modelName.textContent = data.model;
        }

        if (data.engine_online) {
            els.statusDot.classList.add("online");
            els.engineBanner.classList.add("hidden");
        } else {
            els.statusDot.classList.remove("online");
            els.engineBanner.classList.remove("hidden");
        }

        if (data.gpu_name && data.gpu_name !== "CPU Only") {
            const tempStr = data.gpu_temp_c ? ` • ${data.gpu_temp_c}°C` : "";
            const utilStr = data.gpu_util !== undefined ? ` • ${data.gpu_util}% load` : "";
            els.gpuMetaHint.textContent = `${data.gpu_name}${tempStr}${utilStr}`;
        }
    } catch {
        // Silent retry on next poll
    }
}

function resetChat() {
    if (state.abortController) {
        state.abortController.abort();
    }
    state.history = [];
    els.chatBox.innerHTML = "";
    if (els.welcomeHero) {
        els.welcomeHero.classList.remove("hidden");
        els.chatBox.appendChild(els.welcomeHero);
        typesetMath(els.welcomeHero);
    }
}

function exportMarkdown() {
    if (state.history.length === 0) return;
    const md = state.history
        .map((m) => `### ${m.role === "user" ? "Student" : "Qwen4-35B-A3B Tutor"}\n\n${m.content}\n`)
        .join("\n---\n\n");
    const blob = new Blob([md], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `ai-tutor-notes-${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);
}

function autoResizeTextarea() {
    els.prompt.style.height = "auto";
    els.prompt.style.height = `${Math.min(els.prompt.scrollHeight, 180)}px`;
}

// Event Listeners
els.personaSelect.addEventListener("change", (e) => {
    const preset = PERSONAS[e.target.value];
    if (preset) els.sysMsg.value = preset;
});

els.maxTokens.addEventListener("input", (e) => {
    els.maxTokensVal.textContent = e.target.value;
});

els.temperature.addEventListener("input", (e) => {
    els.tempVal.textContent = parseFloat(e.target.value).toFixed(2);
});

els.reasoningBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
        els.reasoningBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.reasoningEffort = btn.dataset.effort;
        els.effortBadge.textContent = btn.textContent;
    });
});

els.prompt.addEventListener("input", autoResizeTextarea);
els.prompt.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendPrompt();
    }
});

els.sendBtn.addEventListener("click", () => sendPrompt());
els.stopBtn.addEventListener("click", () => {
    if (state.abortController) state.abortController.abort();
});
els.resetBtn.addEventListener("click", resetChat);
els.exportBtn.addEventListener("click", exportMarkdown);
els.recheckBtn.addEventListener("click", fetchTelemetry);

els.curlModalBtn.addEventListener("click", () => {
    els.curlBox.textContent = buildCurlString();
    els.curlModal.classList.remove("hidden");
});
els.closeCurlModal.addEventListener("click", () => els.curlModal.classList.add("hidden"));
els.curlModal.addEventListener("click", (e) => {
    if (e.target === els.curlModal) els.curlModal.classList.add("hidden");
});
els.copyCurlBtn.addEventListener("click", async () => {
    await navigator.clipboard.writeText(els.curlBox.textContent);
    els.copyCurlBtn.textContent = "Copied!";
    setTimeout(() => (els.copyCurlBtn.textContent = "Copy cURL"), 1500);
});

els.menuToggle.addEventListener("click", () => {
    els.sidebar.classList.toggle("open");
});

document.querySelectorAll(".starter-card").forEach((card) => {
    card.addEventListener("click", () => sendPrompt(card.dataset.prompt));
});

window.addEventListener("load", () => {
    if (els.welcomeHero) typesetMath(els.welcomeHero);
    fetchTelemetry();
    setInterval(fetchTelemetry, 2500);
});
