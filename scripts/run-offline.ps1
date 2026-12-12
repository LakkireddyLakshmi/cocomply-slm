param(
    [string]$Model = "models\cocomply-q4_k_m.gguf",
    [string]$Corpus = "data\processed\corpus.jsonl",
    [int]$Port = 8000,
    [int]$Threads = 4
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path $Model -PathType Leaf)) { throw "GGUF model not found: $Model" }
if (-not (Test-Path $Corpus -PathType Leaf)) { throw "Retrieval corpus not found: $Corpus" }
$modelPath = (Resolve-Path $Model).Path
$corpusPath = (Resolve-Path $Corpus).Path
docker run --pull=never --rm --name cocomply-local `
    -p "127.0.0.1:${Port}:8000" `
    -e COCOMPLY_THREADS=$Threads `
    -v "${modelPath}:/models/cocomply-q4_k_m.gguf:ro" `
    -v "${corpusPath}:/data/corpus.jsonl:ro" `
    cocomply-local:latest
if ($LASTEXITCODE -ne 0) { throw "Docker serving process exited with code $LASTEXITCODE" }
