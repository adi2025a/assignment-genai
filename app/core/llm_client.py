"""
Wrapper around Google's Gemini generateContent API.

Gemini's request format differs from OpenAI-style APIs (which is what the
Grok client used), so this module exposes the same simple interface as
before (chat_completion(api_key, messages, ...) -> str) while translating
under the hood. summarizer.py and qa_engine.py don't need to know the
difference.

Gemini specifics handled here:
- Endpoint is per-model: /models/{model}:generateContent
- Auth via the x-goog-api-key header (not "Authorization: Bearer ...")
- No "system" role in the message list — system prompts go in a separate
  "systemInstruction" field
- Turns use "user" / "model" roles (not "user" / "assistant")
- Reply text is nested under candidates[0].content.parts[0].text
"""

import time
import requests

from config import GEMINI_API_BASE, GEMINI_MODEL


class GeminiAPIError(Exception):
    """Raised when the Gemini API returns an error or an unexpected response."""


def _to_gemini_contents(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """
    Convert OpenAI-style messages [{"role": "system"|"user"|"assistant", "content": str}]
    into (system_instruction_text, gemini_contents).
    Any "assistant" role becomes "model"; "system" messages are pulled out
    and concatenated into a single system instruction.
    """
    system_parts = []
    contents = []
    for msg in messages:
        role = msg["role"]
        text = msg["content"]
        if role == "system":
            system_parts.append(text)
        else:
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": text}]})

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, contents


def chat_completion(
    api_key: str,
    messages: list[dict],
    model: str = GEMINI_MODEL,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    max_retries: int = 3,
    initial_backoff: float = 2.0,
) -> str:
    """
    Send a chat completion request to Gemini and return the model's reply text.
    Implements automatic retries with exponential backoff for 429 and 503 errors.

    messages: list of {"role": "system"|"user"|"assistant", "content": str}
              (same shape used throughout the app, regardless of provider)
    """
    if not api_key:
        raise GeminiAPIError("No Gemini API key provided.")

    system_instruction, contents = _to_gemini_contents(messages)

    url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    backoff = initial_backoff
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=60)
        except requests.RequestException as e:
            if attempt < max_retries:
                print(f"Network error on attempt {attempt + 1}. Retrying in {backoff}s... Error: {e}")
                time.sleep(backoff)
                backoff *= 2
                continue
            raise GeminiAPIError(f"Network error contacting Gemini API: {e}") from e

        # Handle unauthorized immediately (no retry can fix a bad key)
        if response.status_code in (401, 403):
            raise GeminiAPIError("Invalid Gemini API key (unauthorized).")

        # Handle rate limiting (429) and high server load (503) with backoff
        if response.status_code in (429, 503, 500):
            if attempt < max_retries:
                print(f"Gemini API returned {response.status_code} (overloaded/throttled). "
                      f"Retrying attempt {attempt + 1}/{max_retries} in {backoff}s...")
                time.sleep(backoff)
                backoff *= 2
                continue

        # If we exhausted retries or hit a non-retryable error (e.g., 400 Bad Request, 404 Not Found)
        if response.status_code != 200:
            raise GeminiAPIError(
                f"Gemini API returned status {response.status_code}: {response.text[:300]}"
            )

        # Successfully received 200 OK
        break

    data = response.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError) as e:
        raise GeminiAPIError(f"Unexpected Gemini API response shape: {data}") from e