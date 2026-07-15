"""
Turns extracted paper text into a summary via Gemini.

For now this just truncates long papers to fit comfortably in context.
Step 3 (text_splitter.py + vector_store.py) will replace the truncation
with proper chunking so long papers aren't cut off.
"""

from core.llm_client import chat_completion
from config import MAX_CONTEXT_CHARS

SUMMARY_SYSTEM_PROMPT = (
    "You are a research assistant that writes clear, accurate summaries of "
    "academic papers. Summarize only what is in the provided text — do not "
    "invent results, numbers, or citations."
)

SUMMARY_USER_TEMPLATE = """\
Summarize the following research paper for someone who hasn't read it.

Structure your summary with these sections:
- **Problem / Motivation**: what question or gap the paper addresses
- **Approach / Method**: what the authors did
- **Key Results**: the main findings, with concrete numbers if given
- **Limitations**: anything the authors note as a limitation, if mentioned

Paper text:
\"\"\"
{paper_text}
\"\"\"
"""


def summarize_paper(api_key: str, paper_text: str) -> str:
    truncated = paper_text[:MAX_CONTEXT_CHARS]
    messages = [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": SUMMARY_USER_TEMPLATE.format(paper_text=truncated)},
    ]
    return chat_completion(api_key, messages, max_tokens=1024)