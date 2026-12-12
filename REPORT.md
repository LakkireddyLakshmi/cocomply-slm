# CoComply SLM pipeline — short report

## Scope and reproducibility

The prototype is a local pipeline for public CoComply product/support documentation.
It includes a robots-aware crawler, deterministic SFT and preference data generation,
LoRA SFT, DPO, a GGUF quantization script, local BM25 retrieval and a self-hosted
chat API.
No hosted model inference, synthetic-data API, embedding API or LLM-as-judge is used.
The model download is the only external model artifact; inference and both training
stages run on the operator's machine.

The environment available while implementing this repository was an AMD Ryzen 5
7520U (4 cores/8 logical processors, 13.8 GiB installed RAM) with Radeon 610M
integrated graphics (2 GiB adapter-reported); no CUDA-capable GPU runtime was
detected or used. Python 3.11.9 and project dependencies were installed locally.
The public crawl, full 876-example SFT run, full 876-pair DPO run, and a 15-example
CPU evaluation completed. The final DPO adapter was merged successfully and the
Transformers-backed API was started and queried locally. The Docker Desktop engine
was subsequently repaired; the serving image built successfully and its serving
module imported in a container. The image is 1,038,872,472 bytes and took about nine
minutes to build on this machine. Windows Application Control blocked execution of
the available `llama-quantize.exe`, so GGUF quantization remains incomplete. A
separate 1,798,341,895-byte CPU Transformers image also built; its health endpoint
and local-model chat endpoint responded successfully. An initial broad-question
smoke test retrieved weak context and generated an unsupported answer. The retrieval
stopword list, minimum query-term check and no-match path were corrected. After
rebuilding, the broad question returned a deterministic refusal with no sources. A
specific Data Marketplace question returned a relevant summary and source links,
although one returned source was weakly related. These are smoke tests, not proof
of reliable factual answers. A PyTorch dynamic INT8 alternative was also quantized,
evaluated and served locally; its quality regressed severely and it is not suitable
for deployment. Results below are held-out lexical measurements, not
production-quality or expert compliance evaluation.

## Data pipeline and model choice

The crawler starts at `cocomply.ai` and `support.cocomply.ai`, consults robots policy,
limits itself to same-host pages and waits at least 1.5 seconds between requests per
host. It removes common navigation/boilerplate elements, deduplicates identical page
text, and stores each page with its canonical URL. `cocomply.ai/robots.txt` allows
public crawl except `/api/`, `/flash-news/` and `/careers/apply/`; the support site's
robots path returned 404 during implementation. The crawler proceeds on that
unavailable-policy response and fails closed if a robots policy cannot otherwise
be fetched. It also honors a published `Crawl-delay` if one is present.

The dataset builder makes grounded question/answer examples from headings, page
titles and text excerpts. Source URLs are deterministically partitioned before
chunking, so a page's chunks cannot be on both sides of the split. Train data also
includes four out-of-scope refusal examples. The held-out test contains different
refusal examples and three unsupported-feature/guarantee questions. Preference pairs
are constructed from training records only: correct source-grounded completion
versus a similar-length answer with an invented claim substituted at the end, and
correct refusal versus an invented claim of private-data access. Matching factual
pair lengths helps avoid optimizing for brevity rather than grounding. There is no
model-generated synthetic content.

Observed crawl/data counts: 260 pages (243 main site, 17 support site), 260 unique
sources, 872 factual and 4 refusal training examples, and 182 factual, 3 refusal and
3 adversarial held-out examples. Train/test contain 214/46 source URLs. The 876
preference records are training-derived only.

Chosen base: **Qwen2.5-0.5B-Instruct (0.5B parameters), Apache-2.0**. Its licence
permits commercial use and self-hosting subject to retaining applicable notices.
Always verify the actual downloaded repository's model card and licence. LoRA is a
reasonable memory-constrained choice for this model and avoids full-model optimizer
state. DPO is an inspectable preference stage that can reuse the SFT adapter without
a learned reward model.

## Run settings and observed results

SFT defaults: 3 epochs; 1024 max sequence length; batch size 1; gradient accumulation
8; learning rate 1e-4; LoRA rank 8, alpha 16, dropout 0.05. DPO defaults: 1 epoch;
1024 max sequence length; batch size 1; accumulation 8; learning rate 5e-6; beta 0.1.
The scripts log actual elapsed time and sampled process RSS, plus CUDA peak memory
when applicable.

| Stage | Train examples / preference pairs | Train time | Peak RAM / VRAM | On-disk size |
|---|---:|---:|---:|---:|
| Base | — | — | — | 999,604,126 B |
| Full SFT LoRA | 876 / — | 26,258.2 s (7h 18m) | 5,609.8 MB RSS; no CUDA | Base + 4,382,326 B adapter |
| Full SFT + DPO | — / 876 | 44,984.4 s (12h 30m) | 8,380.7 MB RSS; no CUDA | 1,019,844,689 B adapter-inclusive model directory |
| Merged full DPO HF checkpoint | — | Merge completed | 1,992,044,317 B on disk | 1,992,044,317 B |
| Dynamic INT8 Linear layers | — | Quantization completed | — | 1,054,908,923 B including tokenizer/config |
| GGUF Q4_K_M | Not run | Not run | Not run | Not measured |

| Evaluation stage (15 prompts) | Factual token F1 | Refusal accuracy | Unsupported-claim accept rate | Mean TTFT | Mean generation time | Tokens/s | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.1942 | 0.6667 | 0.3333 | 6.196 s | 24.625 s | 3.66 | 2,409.0 MB |
| Full SFT | 0.4223 | 1.0000 | 1.0000 | 5.1653 s | 18.5882 s | 2.35 | 2,209.2 MB |
| Full SFT + DPO | 0.4223 | 0.6667 | 1.0000 | 3.8815 s | 14.4573 s | 2.79 | 2,169.7 MB |
| Dynamic INT8 | 0.1362 | 0.0000 | 1.0000 | 2.0570 s | 14.4053 s | 4.45 | 3,904.2 MB |
| GGUF Q4_K_M | Not run | Not run | Not run | Not run | Not run | Not run | Not run |

Full SFT used 876 examples for one epoch at 768 tokens, LoRA r8/alpha16, learning
rate 1e-4 and 110 optimizer steps; train loss was 0.01755. Full DPO initialized from
that SFT adapter, used 876 preference pairs for one epoch at 768 tokens, 110 optimizer
steps, learning rate 5e-6 and beta 0.1; train loss was 0.06712.

The balanced 15-prompt evaluation uses 9 factual, 3 refusal and 3 adversarial
held-out prompts, with up to 64 generated tokens. Full SFT improved factual token F1
from 0.1942 to 0.4223 and improved refusal accuracy from 0.6667 to 1.0000. However,
full DPO returned factual F1 unchanged at 0.4223 and reduced lexical refusal accuracy
from 1.0000 to 0.6667. DPO did not provide a measured quality improvement and appears
to weaken one refusal behavior on this small sample. The unsupported-claim metric
was 1.0000 for SFT and DPO and 0.3333 for base under the repository's lexical scorer;
the saved adversarial answers should still be manually reviewed because a "Yes"
response can expose the weakness this metric must not miss.

The factual score is token F1 against held-out text, not semantic accuracy. Refusal
and adversarial scoring are lexical/set-based checks, not a comprehensive
hallucination rate. The adversarial checker treats explicit denial of a guarantee
as rejection, but misses subtler cases. `peak_process_rss_mb` is sampled process RSS
and includes runtime overhead; CUDA memory is separately recorded by training.
All throughput and TTFT figures are CPU-only and machine-specific. *One SFT+DPO
factual prompt took 1,941 seconds to generate; this outlier dominates its mean
generation time, so that figure is not a representative per-query estimate. The
saved comparison includes individual latencies for review.

The dynamic INT8 checkpoint quantizes 169 `Linear` modules and reduces the merged
checkpoint directory from 1,992,044,317 B to 1,054,908,923 B (47.0%). Despite a
higher measured generation rate, the 15-prompt run fell to 0.1362 factual F1 and
0.0000 refusal accuracy; every adversarial prompt was accepted. The API smoke test
returned HTTP 200, but generated nonsensical or fabricated answers. This quantization
is a measured failure, not a recommended serving artifact. Representative outputs
are in [results/quantized-int8-evaluation.json](results/quantized-int8-evaluation.json);
all 15 aligned outputs for base, SFT, SFT+DPO and INT8 are in
[results/quantization-side-by-side.json](results/quantization-side-by-side.json).

## Limitations and next steps

The page-to-question templates are intentionally simple and can produce repetitive
questions or extract text that is not a clean answer. Add human-reviewed, diverse
questions and answer references, broaden the held-out adversarial set, and have
compliance experts verify terminology before production use. The lexical retriever
can miss paraphrases or return weak matches; evaluate retrieval recall and add a
locally served embedding model only after checking its licence and measured cost.
GGUF Q4 quantization and inference through the GGUF Docker image still need
validation. Windows Application Control blocked the locally built quantizer; an
administrator must approve that specific executable before quantization can
proceed. The full-precision Transformers container is a serving alternative, not a
quantized result. Its initial broad-query failure was corrected with a deterministic
no-source refusal. A specific product question returned a relevant summary, but
only one factual API smoke test was successful; weak or misleading retrieval and
factual generation still need broader evaluation. The tested dynamic INT8 API is
deprecated upstream and showed unacceptable quality, so it is only a reproducible
failure case. DPO's small deterministic pairs are a proof of pipeline, not a robust
preference dataset. With more compute/time, review larger curated preference data,
add repeated seeds and confidence intervals, and run a larger expert-rated
evaluation. The system is documentation assistance, not regulatory, legal, or
customer-specific advice.
