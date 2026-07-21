"""Pacote LLM: cliente unificado e prompts especializados."""

from .client import LLMClient, LLMConfig
from .prompts import (
    build_itinerary_prompt,
    build_manual_prompt,
    build_qa_prompt,
    build_summary_prompt,
)

__all__ = [
    "LLMClient",
    "LLMConfig",
    "build_itinerary_prompt",
    "build_manual_prompt",
    "build_qa_prompt",
    "build_summary_prompt",
]
