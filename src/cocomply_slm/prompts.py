SYSTEM_INSTRUCTION = (
    "You are CoComply's documentation assistant. Answer using only the supplied "
    "public CoComply documentation. Do not invent product features, guarantees, "
    "or regulatory advice. If the context does not answer the question, say that "
    "you do not know based on the available CoComply documentation. Be concise."
)


def format_prompt(question: str, context: str) -> str:
    return (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"Documentation context:\n{context}\n\n"
        f"Question: {question.strip()}\n"
        "Answer:\n"
    )
