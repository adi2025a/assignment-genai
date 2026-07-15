"""
Central place for app-wide constants and settings.
Keeping this separate means we can tweak model names, limits, etc.
without touching UI or logic code.
"""

APP_TITLE = "Research Paper Summarizer & Q&A"

# xAI Grok API
GROK_API_BASE = "https://api.x.ai/v1"
GROK_MODEL = "grok-4"          # can be swapped later (e.g. a lighter model)

# UI limits
MAX_CHARS_PREVIEW = 2000        # how much extracted text to show in the preview box

# How much of the paper we send to the LLM in one go.
# Grok has a large context window, but we cap this for cost/latency until
# step 3 adds proper chunking + retrieval for long papers.
MAX_CONTEXT_CHARS = 40_000