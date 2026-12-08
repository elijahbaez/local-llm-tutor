param(
    [string]$Quant = "UD-IQ4_XS",
    [string]$Repo = "unsloth/Qwen4-35B-A3B-GGUF",
    [string]$ModelPath = "",
    [int]$OffloadMoeLayers = 28,
    [int]$ContextSize = 32768,
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command llama-server -ErrorAction SilentlyContinue)) {
    Write-Host "llama-server was not found on PATH." -ForegroundColor Yellow
    Write-Host "Install llama.cpp with CUDA support via:" -ForegroundColor Cyan
    Write-Host "  winget install llama.cpp" -ForegroundColor White
    exit 1
}

$argsList = @(
    "--host", "127.0.0.1",
    "--port", "$Port",
    "-ngl", "99",
    "--flash-attn", "on",
    "--jinja",
    "-c", "$ContextSize",
    "-ot", "per_layer_token_embd=CPU",
    "-ncmoe", "$OffloadMoeLayers"
)

if ($ModelPath -ne "") {
    $argsList = @("-m", $ModelPath) + $argsList
    Write-Host "Starting Qwen4-35B-A3B from local GGUF: $ModelPath" -ForegroundColor Cyan
} else {
    $hfTarget = "${Repo}:${Quant}"
    $argsList = @("-hf", $hfTarget) + $argsList
    Write-Host "Starting Qwen4-35B-A3B Hybrid Offload ($hfTarget)" -ForegroundColor Cyan
}

Write-Host "16GB VRAM + 32GB RAM Hybrid Config: PLE -> CPU/SSD mmap | -ncmoe $OffloadMoeLayers | ctx $ContextSize" -ForegroundColor Green
& llama-server @argsList
