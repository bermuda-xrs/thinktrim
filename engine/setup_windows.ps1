# Installs the ThinkTrim engine on this Windows computer into -Engine (a folder you own).
# Needs Python 3.11 or newer from python.org. Downloads PyTorch and other packages from pip, and llama.cpp from GitHub.
param([Parameter(Mandatory)][string]$Source, [Parameter(Mandatory)][string]$Engine)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$tag = "b12843"

function Invoke-Checked([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "$exe failed ($LASTEXITCODE)" }
}

$python = $null
foreach ($c in @(@("py", "-3"), @("python"))) {
    if (Get-Command $c[0] -ErrorAction SilentlyContinue) {
        $extra = @($c | Select-Object -Skip 1)
        & $c[0] @extra -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
        if ($LASTEXITCODE -eq 0) { $python = $c; break }
    }
}
if (-not $python) { throw "Python 3.11 or newer is needed: install it from https://www.python.org/downloads/ and press Set up again." }

New-Item -ItemType Directory -Force $Engine | Out-Null
Write-Host "== copying the engine"
$src = Join-Path $Engine "src"
New-Item -ItemType Directory -Force $src | Out-Null
Copy-Item (Join-Path $Source "*") $src -Recurse -Force -Exclude ".venv", ".tools", "data", "dist", "build", ".git"

Write-Host "== creating the Python environment"
$extra = @($python | Select-Object -Skip 1)
Invoke-Checked $python[0] ($extra + @("-m", "venv", (Join-Path $Engine "venv")))
$py = Join-Path $Engine "venv\Scripts\python.exe"
$nvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
Invoke-Checked $py @("-m", "pip", "install", "--upgrade", "pip")
if ($nvidia) {
    Write-Host "== installing PyTorch for your NVIDIA card (large download)"
    Invoke-Checked $py @("-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cu128")
} else {
    Write-Host "== installing PyTorch for the processor"
    Invoke-Checked $py @("-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu")
}
Write-Host "== installing the engine"
Invoke-Checked $py @("-m", "pip", "install", "-e", "$($src)[data]")
$optional = @("reasoning-gym")
if ($nvidia) { $optional += "bitsandbytes" }
foreach ($p in $optional) {
    & $py -m pip install $p
    if ($LASTEXITCODE -ne 0) { Write-Host "optional package $p could not be installed; continuing without it" }
}

Write-Host "== getting llama.cpp $tag"
$tools = Join-Path $src ".tools\llama-src"
New-Item -ItemType Directory -Force $tools | Out-Null
if (-not (Get-ChildItem $tools -Directory -Filter "llama.cpp-*")) {
    $zip = Join-Path $tools "source.zip"
    Invoke-WebRequest "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$tag.zip" -OutFile $zip
    Expand-Archive $zip $tools -Force
    Remove-Item $zip
}
$llama = Join-Path $Engine "llama"
if (-not (Test-Path (Join-Path $llama "llama-server.exe"))) {
    $zip = Join-Path $Engine "llama.zip"
    Invoke-WebRequest "https://github.com/ggml-org/llama.cpp/releases/download/$tag/llama-$tag-bin-win-vulkan-x64.zip" -OutFile $zip
    Expand-Archive $zip $llama -Force
    Remove-Item $zip
}
Set-Content (Join-Path $Engine "ready.txt") $tag -Encoding utf8
Write-Host "== finished"
