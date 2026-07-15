# Gemini OpenAI-Style API Wrapper

A lightweight, resilient Python wrapper that translates OpenAI/Grok-style chat completion payloads into Google's native Gemini API format. 

This wrapper allows downstream applications—like `summarizer.py` and `qa_engine.py`—to seamlessly interact with the Gemini API without changing their original message formats or query structures.

---

## Features

* 🔄 **Drop-in Compatibility**: Emulates standard OpenAI-style chat completion logic (`chat_completion(api_key, messages, ...)`).
* 🧠 **Under-the-Hood Translation**: 
  * Map roles cleanly (`assistant` ➔ `model`).
  * Automatically extract `system` instructions from your message list and route them to Gemini's native `systemInstruction` field.
  * Parse nested response candidate structures down to clean reply text.
* 🛡️ **Built-in Resilience**: Implements automatic exponential backoff to recover from temporary network glitches, rate limiting (`429`), and server overload (`503` / `500`).

---

## File Structure

```text
├── config.py           # Stores GEMINI_API_BASE and GEMINI_MODEL configurations
├── gemini_wrapper.py   # The core API translation and retry wrapper
├── summarizer.py       # Module utilizing the wrapper for text summarization
└── qa_engine.py        # Module utilizing the wrapper for Question & Answering