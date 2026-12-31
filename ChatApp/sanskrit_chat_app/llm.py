from __future__ import annotations

from typing import Protocol

import google.generativeai as genai
import requests


class LLMTextClient(Protocol):
    def is_configured(self) -> bool:
        ...

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


class GeminiTutorClient:
    def __init__(self, api_key: str | None, model_name: str):
        self.api_key = api_key
        self.model_name = model_name

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError("Missing GEMINI_API_KEY")

        genai.configure(api_key=self.api_key)
        model = genai.GenerativeModel(self.model_name, system_instruction=system_prompt)
        response = model.generate_content(user_prompt)
        return (response.text or "").strip()


class LocalLlamaClient:
    def __init__(self, endpoint: str, model_name: str):
        self.endpoint = endpoint.rstrip("/")
        self.model_name = model_name

    def is_configured(self) -> bool:
        return bool(self.endpoint and self.model_name)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if not self.is_configured():
            raise RuntimeError("Missing local Llama endpoint/model configuration")

        response = requests.post(
            f"{self.endpoint}/api/generate",
            json={
                "model": self.model_name,
                "system": system_prompt,
                "prompt": user_prompt,
                "stream": False,
            },
            timeout=180,
        )
        response.raise_for_status()
        payload = response.json()
        return str(payload.get("response") or "").strip()
