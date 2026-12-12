"""Local FastAPI chat service with BM25 retrieval and GGUF inference."""

from __future__ import annotations

import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from cocomply_slm.prompts import format_prompt

BASE_DIR = Path(__file__).resolve().parents[2]
WEB_FILE = Path(os.environ.get("COCOMPLY_WEB", str(BASE_DIR / "web" / "index.html")))
MODEL_PATH = Path(os.environ.get("COCOMPLY_MODEL", "models/cocomply-q4_k_m.gguf"))
CORPUS_PATH = Path(os.environ.get("COCOMPLY_CORPUS", "data/processed/corpus.jsonl"))
MODEL_BACKEND = os.environ.get("COCOMPLY_BACKEND", "auto").casefold()
NO_RELEVANT_SOURCE_ANSWER = (
    "I don't have enough relevant CoComply documentation to answer that."
)


def terms(text: str) -> list[str]:
    ignored = {
        "a", "an", "and", "are", "can", "do", "does", "for", "from", "how", "in",
        "is", "it", "of", "on", "or", "support", "the", "this", "to", "what",
        "when", "where", "which", "who", "why", "with", "you", "your",
        "cocomply",
    }
    return [word for word in re.findall(r"[a-z0-9]{2,}", text.casefold()) if word not in ignored]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    backend = MODEL_BACKEND
    if backend == "auto":
        backend = "gguf" if MODEL_PATH.suffix.casefold() == ".gguf" else "transformers"
    if backend not in {"gguf", "transformers", "transformers-int8"}:
        raise RuntimeError(f"Unsupported model backend: {backend}")
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found: {MODEL_PATH}")
    if not CORPUS_PATH.is_file():
        raise RuntimeError(f"Retrieval corpus not found: {CORPUS_PATH}")
    with CORPUS_PATH.open(encoding="utf-8") as file:
        app.state.corpus = [json.loads(line) for line in file]
    if not app.state.corpus:
        raise RuntimeError(f"Retrieval corpus is empty: {CORPUS_PATH}")
    app.state.index = BM25Okapi([terms(item["text"]) for item in app.state.corpus])
    app.state.backend = backend
    if backend == "gguf":
        if not MODEL_PATH.is_file():
            raise RuntimeError(f"GGUF model must be a file: {MODEL_PATH}")
        from llama_cpp import Llama

        app.state.model = Llama(
            model_path=str(MODEL_PATH),
            n_ctx=int(os.environ.get("COCOMPLY_CONTEXT", "2048")),
            n_threads=int(os.environ.get("COCOMPLY_THREADS", str(os.cpu_count() or 4))),
            verbose=False,
        )
    else:
        if not MODEL_PATH.is_dir():
            raise RuntimeError(f"Transformers model must be a directory: {MODEL_PATH}")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(max(1, min(4, int(os.environ.get(
            "COCOMPLY_THREADS", str(os.cpu_count() or 4)
        )))))
        app.state.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_PATH), local_files_only=True
        )
        if backend == "transformers-int8":
            from cocomply_slm.quantize_int8 import load_quantized_model

            app.state.model = load_quantized_model(MODEL_PATH)
        else:
            app.state.model = AutoModelForCausalLM.from_pretrained(
                str(MODEL_PATH), local_files_only=True
            ).eval()
    yield


app = FastAPI(title="CoComply Local Assistant", lifespan=lifespan)


@app.get("/")
def home():
    if not WEB_FILE.is_file():
        raise HTTPException(status_code=404, detail="Chat interface is unavailable")
    return FileResponse(WEB_FILE)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH.name, "backend": app.state.backend}


@app.post("/api/chat")
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be blank")
    tokens = terms(question)
    if len(set(tokens)) < 2:
        return {"answer": NO_RELEVANT_SOURCE_ANSWER, "sources": []}
    scores = app.state.index.get_scores(tokens)
    order = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
    matches = [
        app.state.corpus[idx]
        for idx in order[:3]
        if scores[idx] > 0
        and len(set(tokens) & set(terms(app.state.corpus[idx]["text"]))) >= min(2, len(set(tokens)))
    ]
    context = "\n\n".join(item["text"] for item in matches)
    if not context:
        return {
            "answer": NO_RELEVANT_SOURCE_ANSWER,
            "sources": [],
        }
    prompt = format_prompt(question, context)
    if app.state.backend == "gguf":
        result = app.state.model.create_completion(
            prompt,
            max_tokens=192,
            temperature=0.0,
            stop=["\nQuestion:", "\nDocumentation context:"],
        )
        answer = result["choices"][0]["text"].strip()
    else:
        import torch

        inputs = app.state.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=2048
        )
        with torch.inference_mode():
            output = app.state.model.generate(
                **inputs,
                max_new_tokens=192,
                do_sample=False,
                pad_token_id=(
                    app.state.tokenizer.pad_token_id
                    if app.state.tokenizer.pad_token_id is not None
                    else app.state.tokenizer.eos_token_id
                ),
            )
        answer = app.state.tokenizer.decode(
            output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
    return {
        "answer": answer,
        "sources": [{"title": item["title"], "url": item["url"]} for item in matches],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("cocomply_slm.serve:app", host="127.0.0.1", port=8000)
