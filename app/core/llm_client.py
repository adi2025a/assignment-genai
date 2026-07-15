"""
Wrapper around xAI's Grok chat completions endpoint.
Kept separate from summarizer.py / qa_engine.py so both can reuse the same
low-level "send messages, get text back" call without duplicating request
handling / error handling.
"""

import requests

from config import GROK_API_BASE, GROK_MODEL


class GrokAPIError(Exception):
    """Raised when the Grok API returns an error or an unexpected response."""


def chat_completion(
    api_key: str,
    messages: list[dict],
    model: str = GROK_MODEL,
    temperature: float = 0.3,
    max_tokens: int = 1024,
) -> str:
    """
    Send a chat completion request to Grok and return the assistant's
    reply text.

    messages: list of {"role": "system"|"user"|"assistant", "content": str}
    """
    if not api_key:
        raise GrokAPIError("No Grok API key provided.")

    url = f"{GROK_API_BASE}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
    except requests.RequestException as e:
        raise GrokAPIError(f"Network error contacting Grok API: {e}") from e

    if response.status_code == 401:
        raise GrokAPIError("Invalid Grok API key (401 Unauthorized).")
    if response.status_code != 200:
        raise GrokAPIError(
            f"Grok API returned status {response.status_code}: {response.text[:300]}"
        )

    data = response.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as e:
        raise GrokAPIError(f"Unexpected Grok API response shape: {data}") from e