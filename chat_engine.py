import os
import re

from dotenv import load_dotenv
from groq import Groq

from pdf_processor import Chunk

load_dotenv()

SYSTEM_PROMPT = (
    "You are a document assistant. Answer only from the provided excerpts. "
    "Always mention which page your answer comes from. "
    'If answer not found say: "This information is not in the document."'
)

MODEL = "llama-3.3-70b-versatile"

_conversation_history: list[dict[str, str]] = []


def _get_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set")
    return Groq(api_key=api_key)


def _format_excerpts(chunks: list[Chunk]) -> str:
    formatted = []
    for chunk in chunks:
        formatted.append(
            f"[Page {chunk['page_number']}, Chunk {chunk['chunk_index']}]\n{chunk['text']}"
        )
    return "\n\n".join(formatted)


def _extract_source_pages(answer: str, chunks: list[Chunk]) -> list[int]:
    pages_from_answer = {
        int(match) for match in re.findall(r"\bpage\s+(\d+)\b", answer, re.IGNORECASE)
    }
    if pages_from_answer:
        return sorted(pages_from_answer)

    return sorted({chunk["page_number"] for chunk in chunks})


def get_history() -> list[dict[str, str]]:
    return list(_conversation_history)


def clear_history() -> None:
    global _conversation_history
    _conversation_history = []


def ask(question: str, chunks: list[Chunk]) -> tuple[str, list[int]]:
    excerpts = _format_excerpts(chunks)
    user_prompt = (
        f"Answer using only these excerpts:\n\n{excerpts}\n\n"
        f"Question: {question}"
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(_conversation_history)
    messages.append({"role": "user", "content": user_prompt})

    client = _get_client()
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.2,
    )

    answer = response.choices[0].message.content or ""
    source_pages = _extract_source_pages(answer, chunks)

    _conversation_history.append({"role": "user", "content": question})
    _conversation_history.append({"role": "assistant", "content": answer})

    return answer, source_pages
