"""
Simple chat/Q&A over the paper.

No chunking or retrieval yet — we just send the (truncated) paper text
as context on every turn, along with prior chat history, so Gemini can
answer follow-up questions. If papers start getting cut off in practice,
that's the signal to add text_splitter.py + vector_store.py later.
"""

from core.llm_client import chat_completion
from config import MAX_CONTEXT_CHARS

QA_SYSTEM_TEMPLATE = """\
You are a research assistant answering questions about a specific paper.
Only use the paper text below to answer. If the answer isn't in the text,
say so instead of guessing.

Paper text:
\"\"\"
{paper_text}
\"\"\"
"""


def ask_question(api_key: str, paper_text: str, chat_history: list[dict], question: str) -> str:
    """
    chat_history: list of {"role": "user"|"assistant", "content": str}
                  (prior turns, NOT including the new question)
    question: the new user question
    """
    truncated = paper_text[:MAX_CONTEXT_CHARS]

    messages = [
        {"role": "system", "content": QA_SYSTEM_TEMPLATE.format(paper_text=truncated)},
        *chat_history,
        {"role": "user", "content": question},
    ]
    return chat_completion(api_key, messages, max_tokens=768)