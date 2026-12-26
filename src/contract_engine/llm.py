"""Pluggable LLM provider layer: Gemini (google-genai), OpenAI/vLLM/Ollama, HuggingFace+PEFT LoRA, and deterministic fallback."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from pydantic import BaseModel


@dataclass
class LLMUsage:
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class LLMClient:
    """Unified GenAI LLM gateway supporting Gemini, OpenAI/vLLM/Ollama, HF+LoRA, and offline deterministic mode."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        adapter_path: Optional[str] = None,
        temperature: float = 0.0,
    ) -> None:
        self.provider = (provider or os.getenv("GENAI_PROVIDER", "auto")).lower()
        self.model = model or os.getenv("GENAI_MODEL", "")
        self.adapter_path = adapter_path or os.getenv("LORA_ADAPTER_PATH")
        self.temperature = temperature
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None

        if self.provider == "auto":
            if os.getenv("GEMINI_API_KEY"):
                self.provider = "gemini"
                self.model = self.model or "gemini-2.5-flash"
            elif os.getenv("OPENAI_API_KEY"):
                self.provider = "openai"
                self.model = self.model or "gpt-4o-mini"
            elif os.getenv("OLLAMA_BASE_URL"):
                self.provider = "ollama"
                self.model = self.model or "qwen2.5:7b-instruct"
            else:
                self.provider = "deterministic"
                self.model = self.model or "deterministic-local-v1"

    def is_live_llm(self) -> bool:
        return self.provider in ("gemini", "openai", "ollama", "hf_lora")

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Optional[type[BaseModel]] = None,
    ) -> tuple[Optional[Dict[str, Any]], LLMUsage]:
        """Generate structured JSON from the configured LLM provider with token/latency accounting."""
        t0 = time.perf_counter()
        if self.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt, schema_model, t0)
        if self.provider in ("openai", "ollama"):
            return self._call_openai_compat(system_prompt, user_prompt, t0)
        if self.provider == "hf_lora":
            return self._call_hf_lora(system_prompt, user_prompt, t0)
        return None, LLMUsage(
            provider="deterministic",
            model=self.model,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Optional[type[BaseModel]],
        t0: float,
    ) -> tuple[Optional[Dict[str, Any]], LLMUsage]:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        cfg_kwargs: Dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": self.temperature,
            "response_mime_type": "application/json",
        }
        if schema_model is not None:
            cfg_kwargs["response_schema"] = schema_model
        resp = client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        raw = resp.text or "{}"
        parsed = json.loads(raw)
        meta = getattr(resp, "usage_metadata", None)
        p_tok = getattr(meta, "prompt_token_count", 0) or 0
        c_tok = getattr(meta, "candidates_token_count", 0) or 0
        return parsed, LLMUsage(
            provider="gemini",
            model=self.model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            estimated_cost_usd=round(p_tok * 1.5e-7 + c_tok * 6e-7, 6),
        )

    def _call_openai_compat(
        self,
        system_prompt: str,
        user_prompt: str,
        t0: float,
    ) -> tuple[Optional[Dict[str, Any]], LLMUsage]:
        from openai import OpenAI

        base_url = os.getenv("OLLAMA_BASE_URL") if self.provider == "ollama" else os.getenv("OPENAI_BASE_URL")
        api_key = os.getenv("OPENAI_API_KEY", "ollama")
        client = OpenAI(api_key=api_key, base_url=base_url)
        resp = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = resp.choices[0].message.content or "{}"
        usage = resp.usage
        p_tok = usage.prompt_tokens if usage else 0
        c_tok = usage.completion_tokens if usage else 0
        return json.loads(content), LLMUsage(
            provider=self.provider,
            model=self.model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            estimated_cost_usd=round(p_tok * 1.5e-7 + c_tok * 6e-7, 6),
        )

    def _call_hf_lora(
        self,
        system_prompt: str,
        user_prompt: str,
        t0: float,
    ) -> tuple[Optional[Dict[str, Any]], LLMUsage]:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._hf_model is None:
            self._hf_tokenizer = AutoTokenizer.from_pretrained(self.model)
            base = AutoModelForCausalLM.from_pretrained(
                self.model,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            if self.adapter_path:
                from peft import PeftModel

                base = PeftModel.from_pretrained(base, self.adapter_path)
            self._hf_model = base

        prompt = f"System: {system_prompt}\nUser: {user_prompt}\nAssistant (JSON):"
        inputs = self._hf_tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            out = self._hf_model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=self.temperature > 0,
            )
        decoded = self._hf_tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        start, end = decoded.find("{"), decoded.rfind("}")
        parsed = json.loads(decoded[start : end + 1]) if start != -1 and end > start else {}
        return parsed, LLMUsage(
            provider="hf_lora",
            model=f"{self.model}+{self.adapter_path or 'base'}",
            prompt_tokens=int(inputs["input_ids"].shape[1]),
            completion_tokens=int(out.shape[1] - inputs["input_ids"].shape[1]),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
