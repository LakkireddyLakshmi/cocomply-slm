# CoComply self-hosted SLM

This repository implements a reproducible public-content-to-local-model pipeline:
robots-aware crawl, source-linked SFT data, LoRA supervised fine-tuning, deterministic
DPO, GGUF quantization, local retrieval-backed API/UI, and reference-based evaluation.
It does not call any hosted model, embedding, fine-tuning, or judge API. Questions are
template-derived from source passages and preference contrasts are rule-built; no
LLM-generated answers, teacher model or judge model are used.

## Model and hardware

- **Base/fine-tuning model:** `Qwen/Qwen2.5-0.5B-Instruct`, 0.5B parameters.
- **Model licence:** Apache License 2.0 (commercial use and self-hosting permitted;
  retain the licence and notices). Check the model-card and repository licence again
  when downloading; do not substitute another Qwen family/version without checking
  its terms. No other model is used.
- **Training choice:** LoRA, rank 8 on attention projections, avoids updating/storing
  all 0.5B weights and is practical on a CPU-only laptop. QLoRA is not used because
  its usual bitsandbytes path is not a dependable Windows/CPU choice. DPO updates the
  SFT adapter with hand-constructed preference pairs.
- **Available machine checked for this run:** AMD Ryzen 5 7520U, 4 cores / 8 logical
  processors, 13.8 GiB installed RAM, and AMD Radeon 610M integrated graphics
  (2 GiB adapter-reported). No CUDA-capable GPU runtime was detected; the iGPU was
  not used. A 260-page crawl, data preparation, 32-example CPU SFT and 32-pair CPU
  DPO smoke run, full 876-example SFT run, full 876-pair DPO run, 15-example CPU
  evaluation, real merged-model Transformers API check, and 9 focused tests have
  completed. A PyTorch dynamic INT8 checkpoint was generated, evaluated and served
  locally; its quality regressed substantially and it should not be deployed. The
  GGUF Docker image builds and the serving module imports, but GGUF quantization
  remains blocked by Windows Application Control. A full-precision Transformers
  container also starts. Broad questions with weak search terms now get a refusal;
  one specific Data Marketplace question returned a relevant answer and sources.
  These are smoke tests, not proof of reliable factual answers. See
  [REPORT.md](REPORT.md) for measurements and limitations.

The public weights and tokenizer must be downloaded once for training. This is a
download of open-weight files, not a hosted inference or training API. For a fully
offline inference machine, pre-download the GGUF, Docker image and all Docker layers.

## Prerequisites

- Python 3.10+ and Git.
- For training: a CPU with enough available RAM for the base model and optimizer;
  a CUDA GPU is optional. CPU runs will be slow.
- For quantization: a local [llama.cpp](https://github.com/ggml-org/llama.cpp) checkout
  with its HF-to-GGUF converter and `llama-quantize` binary. If Windows Application
  Control blocks the binary, ask an administrator to approve the trusted tool; do
  not disable the security policy.
- For serving: Docker Desktop (or a local installation of `llama-cpp-python`).

Run commands from this project directory in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements-training.txt
```

The runtime packages for the API are separate:

```powershell
python -m pip install -r requirements-serving.txt
```

## Reproduce the pipeline

### 1. Crawl public pages

```powershell
python -m cocomply_slm.crawl --max-pages 300 --delay 1.5
```

The crawler reads each host's `robots.txt`, follows same-host sitemap/page links,
uses at least a 1.5 second per-host request interval, removes common page chrome,
and deduplicates identical page text. It writes one JSON record per page to
`data/raw/pages.jsonl`; each record includes its canonical source URL. The main
site's policy permits public paths but disallows `/api/`, `/flash-news/`, and
`/careers/apply/`; the crawler respects those rules. The support site's robots URL
returned 404 during preparation; RFC 9309 treats that response as no published
policy, so the crawler proceeds cautiously with the same-host and rate-limit
restrictions. A robots fetch error other than 404 blocks that host while the other
site can still be crawled.

### 2. Prepare SFT, preference and held-out evaluation data

```powershell
python -m cocomply_slm.prepare --source data/raw/pages.jsonl --output data/processed
python -m cocomply_slm.preferences --train data/processed/train.jsonl
```

Questions are deterministically formed from page headings/title and paired with
source text as evidence. The generated prompt includes a newline before the answer
so prompt and completion tokenize consistently. Source URLs are assigned to a stable train/test partition
before chunking, avoiding URL leakage across splits. The output includes:

- `train.jsonl`: factual prompt/completion records plus out-of-scope refusal examples.
- `test.jsonl`: held-out factual records, distinct refusal questions, and adversarial
  unsupported-feature questions with reference refusals.
- `corpus.jsonl`: deduplicated text chunks and their source URLs for local retrieval.
- `stats.json`: reproducible page, example and held-out source counts.
- `preferences.jsonl`: factual answers preferred over similar-length answers with
  invented claims substituted at the end; safe refusals preferred over fabricated
  answers to unknown prompts.

These are deterministic templates, not model-generated synthetic examples. Review
the corpus and a sample of each split before training; exclude irrelevant or
low-quality pages at the source if needed. No customer data or login-protected
content is collected. Generated data, model weights and run outputs are git-ignored.

### 3. Supervised fine-tuning

Download the open weights once; training and inference then load only this local
directory:

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='models/base')"
```

```powershell
python -m cocomply_slm.train_sft --model models/base --train data/processed/train.jsonl --output outputs/sft
```

Defaults: Qwen2.5-0.5B-Instruct, 3 epochs, sequence length 1024, micro-batch 1,
gradient accumulation 8, learning rate `1e-4`, LoRA rank/alpha `8/16`, dropout
`0.05`, AdamW defaults from Transformers/TRL, no mixed precision. CPU execution is
supported; CUDA is used automatically when PyTorch detects it. The script writes
the adapter and `run_metrics.json` (elapsed training seconds, loss, process RSS and
CUDA peak memory when available).

### 4. Preference optimization (DPO)

```powershell
python -m cocomply_slm.train_dpo --base-model models/base --pairs data/processed/preferences.jsonl `
  --sft-adapter outputs/sft-full-768-nockpt --output outputs/dpo-full-768 `
  --epochs 1 --max-length 768 --no-gradient-checkpointing
```

DPO is selected over reward-model/PPO/GRPO to avoid training a separate reward model
and to keep the feedback signal inspectable. Defaults: one epoch, batch 1,
accumulation 8, learning rate `5e-6`, beta `0.1`, sequence length 1024. The preference
pairs explicitly contrast grounded text with a similarly sized answer whose ending
is replaced by an invented product guarantee, and a correct refusal with a fabricated
claim of access to private customer records. Similar-length factual pairs reduce the
risk of teaching the model to prefer brevity alone. Nothing is sent to a judge.

Reward hacking is mitigated by constructing pairs with a single targeted failure
mode, keeping source-level holdout pages and distinct refusal/adversarial prompts
out of training, checking refusal and unsupported-claim acceptance separately, and
reviewing saved outputs rather than optimizing on evaluation results. The fixed
adversarial set is a small smoke test, not proof against all hallucinations.

### 5. Merge, quantize and package

```powershell
python -m cocomply_slm.merge_adapter --base-model models/base --adapter outputs/dpo-full-768 --output outputs/merged-dpo-full
python -m pip install gguf
.\scripts\quantize.ps1 -LlamaCppDir C:\src\llama.cpp `
  -QuantizerPath .build\llama.cpp\bin\Release\llama-quantize.exe
```

The script converts the merged Hugging Face model to F16 GGUF then quantizes to
`Q4_K_M`. Build llama.cpp with its normal Windows CMake instructions so
`llama-quantize.exe` exists. The optional `-QuantizerPath` supports builds kept
outside the llama.cpp source checkout. If Windows Application Control blocks the
quantizer, ask an administrator to approve this trusted executable; do not disable
the security policy. Keep the upstream model licence and notices with any
redistributed weights.

On a CPU-only machine, the project also provides an experimental PyTorch dynamic
INT8 fallback:

```powershell
python -m cocomply_slm.quantize_int8 --model outputs\merged-dpo-full --output outputs\quantized-dynamic-int8
python -m cocomply_slm.evaluate --device cpu --max-eval-examples 15 --max-new-tokens 64 `
  --quantized-only --quantized-int8 outputs\quantized-dynamic-int8 --output outputs\evaluation-int8
```

This compresses `Linear` layers, not all model weights, and uses a PyTorch
quantization API that is deprecated upstream. The measured checkpoint directory
was 1,054,908,923 bytes, but quality regressed severely; review
[the INT8 evaluation](results/quantized-int8-evaluation.json) and do not deploy
this fallback. The [15-prompt aligned comparison](results/quantization-side-by-side.json)
contains base, SFT, SFT+DPO and INT8 outputs for the same held-out questions. GGUF
remains preferred when a permitted local llama.cpp quantizer is available.

### 6. Run the local API and chat UI

Build the serving image once while build dependencies are available:

```powershell
docker build -t cocomply-local:latest .
```

The image build and serving-module import were verified with Docker Desktop. To run
it with local weights and the prepared local corpus mounted read-only:

```powershell
$model = (Resolve-Path .\models\cocomply-q4_k_m.gguf).Path
$corpus = (Resolve-Path .\data\processed\corpus.jsonl).Path
docker run --pull=never --rm --name cocomply-local `
  -p "127.0.0.1:8000:8000" `
  -e COCOMPLY_THREADS=4 `
  -v "${model}:/models/cocomply-q4_k_m.gguf:ro" `
  -v "${corpus}:/data/corpus.jsonl:ro" `
  cocomply-local:latest
```

Open `http://localhost:8000`. The app uses a local BM25 corpus and local
`llama-cpp-python` GGUF inference; it does not make outbound model/API calls.
`POST /api/chat` accepts `{"question":"..."}` and returns an answer and source URLs.
The image, Docker layers, GGUF and corpus must already be on the machine before it
is disconnected. Model-backed serving still requires a successfully quantized GGUF;
the container has not yet been tested with model inference. Without Docker, set
`COCOMPLY_MODEL` and `COCOMPLY_CORPUS`. A
`.gguf` file selects llama.cpp; a local Hugging Face model directory selects the
Transformers CPU backend. To serve the experimental INT8 checkpoint, install the
training dependencies and select its backend explicitly:

```powershell
python -m pip install -r requirements-training.txt
$env:COCOMPLY_MODEL = "outputs\quantized-dynamic-int8"
$env:COCOMPLY_BACKEND = "transformers-int8"
$env:COCOMPLY_CORPUS = "data\processed\corpus.jsonl"
python -m cocomply_slm.serve
```

If quantization is blocked, the uncompressed DPO model can instead be served in a
separate CPU-only Transformers image. This does not fulfill the assignment's
quantization requirement and uses more memory. The image was tested, but its chat
smoke test exposed a weak-match case; the API now refuses when no relevant source
is found. This verifies the abstention path, not factual answer quality:

```powershell
docker build -f Dockerfile.transformers -t cocomply-local-transformers:latest .
$model = (Resolve-Path .\outputs\merged-dpo-full).Path
$corpus = (Resolve-Path .\data\processed\corpus.jsonl).Path
docker run --pull=never --rm --name cocomply-transformers `
  -p "127.0.0.1:8000:8000" `
  -e COCOMPLY_MODEL=/models/merged-dpo-full `
  -e COCOMPLY_BACKEND=transformers `
  -e COCOMPLY_CORPUS=/data/corpus.jsonl `
  -e COCOMPLY_THREADS=4 `
  -v "${model}:/models/merged-dpo-full:ro" `
  -v "${corpus}:/data/corpus.jsonl:ro" `
  cocomply-local-transformers:latest
```

Once the container starts, open `http://localhost:8000`. Download the image,
checkpoint and corpus before disconnecting from the internet; inference itself
loads the checkpoint locally.

The regular Transformers CPU backend loads an unquantized local Hugging Face
directory:

```powershell
python -m pip install fastapi uvicorn rank-bm25
$env:COCOMPLY_MODEL = "outputs\merged-dpo-full"
$env:COCOMPLY_BACKEND = "transformers"
$env:COCOMPLY_CORPUS = "data\processed\corpus.jsonl"
python -m cocomply_slm.serve
```

The Transformers backend is unquantized and will use more memory and run more
slowly than GGUF. The GGUF image remains the intended setup when quantization is
available.

### 7. Evaluate and save side-by-side examples

```powershell
python -m cocomply_slm.evaluate --base-model models/base --sft-adapter outputs/sft-full-768-nockpt --dpo-adapter outputs/dpo-full-768 --output outputs/evaluation-full --device cpu
```

The script compares base, SFT, SFT+DPO and (when present) quantized checkpoints on
the same held-out questions. Use `--max-eval-examples 15 --max-new-tokens 64` for a faster, category-balanced
CPU smoke evaluation; use the default full test set for final metrics. Use `--device cuda`
on a supported host. Training/evaluation load model and adapter
files from local paths only; no online inference or model lookup occurs. It records
`outputs/evaluation/metrics.json`, one JSONL of examples per stage, and
`comparison.json` (up to 15 side-by-side cases). Metrics are reference token F1,
refusal accuracy, unsupported-claim acceptance on adversarial prompts, TTFT,
generation tokens/second, sampled peak process RSS, and model size on disk. A small
non-LLM local lexical test is used; there is no LLM judge. TTFT and speed are
machine/runtime-specific. Manually review the saved answers and report failure
cases; the lexical/reference metrics are not a substitute for expert review. The
included [15-case CPU smoke output](results/smoke-comparison.json) is illustrative;
it is not a full-test evaluation and includes known failures.

Run focused tests:

```powershell
python -m unittest discover -s tests -v
```

## Project layout

- `src/cocomply_slm/crawl.py` — public crawler and text cleanup.
- `src/cocomply_slm/prepare.py` — deterministic source-linked SFT/test construction.
- `src/cocomply_slm/preferences.py` — explicit DPO preference construction.
- `src/cocomply_slm/train_sft.py`, `train_dpo.py` — local LoRA training stages.
- `src/cocomply_slm/merge_adapter.py` — merge final PEFT adapter.
- `src/cocomply_slm/quantize_int8.py` — experimental local dynamic INT8 checkpoint.
- `scripts/quantize.ps1` — GGUF conversion and Q4_K_M quantization.
- `src/cocomply_slm/serve.py`, `web/index.html` — local retrieval-backed API and UI.
- `src/cocomply_slm/evaluate.py` — local quality and serving-cost evaluation.
- [REPORT.md](REPORT.md) — concise results report and actual-run measurement table.
