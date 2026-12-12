param(
    [Parameter(Mandatory = $true)][string]$LlamaCppDir,
    [string]$QuantizerPath,
    [string]$MergedModel = "outputs\merged-dpo-full",
    [string]$Output = "models\cocomply-q4_k_m.gguf",
    [string]$Quantization = "Q4_K_M"
)

$ErrorActionPreference = "Stop"
$converter = Join-Path $LlamaCppDir "convert_hf_to_gguf.py"
if ([string]::IsNullOrWhiteSpace($QuantizerPath)) {
    $quantizer = Join-Path $LlamaCppDir "build\bin\Release\llama-quantize.exe"
    if (-not (Test-Path $quantizer)) {
        $quantizer = Join-Path $LlamaCppDir "bin\Release\llama-quantize.exe"
    }
}
else {
    $quantizer = $QuantizerPath
}
if (-not (Test-Path $converter)) { throw "llama.cpp converter not found: $converter" }
if (-not (Test-Path $quantizer)) { throw "llama-quantize.exe not found: $quantizer" }
if (-not (Test-Path $MergedModel)) { throw "Merged model not found: $MergedModel" }

$temporary = "$Output.tmp.gguf"
New-Item -ItemType Directory -Force -Path (Split-Path $Output -Parent) | Out-Null
try {
    python $converter $MergedModel --outfile $temporary --outtype f16
    if ($LASTEXITCODE -ne 0) { throw "HF-to-GGUF conversion failed with exit code $LASTEXITCODE" }
    & $quantizer $temporary $Output $Quantization
    if ($LASTEXITCODE -ne 0) { throw "GGUF quantization failed with exit code $LASTEXITCODE" }
}
finally {
    if (Test-Path $temporary) { Remove-Item -LiteralPath $temporary }
}
Write-Output "Quantized model saved: $Output"
