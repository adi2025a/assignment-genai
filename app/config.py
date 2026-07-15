"""
Central place for app-wide constants and settings.
Keeping this separate means we can tweak model names, limits, etc.
without touching UI or logic code.
"""

APP_TITLE = "Research Paper Summarizer & Q&A"

# Google Gemini API
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_MODEL = "gemini-3.5-flash"   # can be swapped later (e.g. a lighter/cheaper model)

# UI limits
MAX_CHARS_PREVIEW = 2000        # how much extracted text to show in the preview box

# How much of the paper we send to the LLM in one go.
# Gemini has a large context window, but we cap this for cost/latency until
# we add proper chunking + retrieval for very long papers.
MAX_CONTEXT_CHARS = 40_000