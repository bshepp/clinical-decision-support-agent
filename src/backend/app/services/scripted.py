"""
Scripted stand-in for MedGemma: replays prepared raw text through the real
parsing path (JSON extraction, truncation repair, validation). No network,
no API key, no OpenAI client.
"""
from __future__ import annotations

import asyncio
from typing import Any, Mapping, Optional

from pydantic import BaseModel

from app.services.medgemma import MedGemmaService


class ScriptedMedGemma(MedGemmaService):
    is_scripted = True

    def __init__(self, responses: Mapping[str, Any]):
        super().__init__(base_url="", api_key="", model_id="scripted")
        self._responses = dict(responses)
        self.response_models: list[type[BaseModel]] = []
        self.prompts: list[tuple[str, str]] = []

    async def check_readiness(self) -> bool:
        return True

    async def generate_structured_detailed(self, prompt, response_model, *args, **kwargs):
        self.response_models.append(response_model)
        return await super().generate_structured_detailed(prompt, response_model, *args, **kwargs)

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 0,
        temperature: float = 0.3,
    ) -> str:
        name = self._current_response_model or ""
        self.prompts.append((name, f"{system_prompt or ''}\n\n{prompt}"))
        self._last_finish_reason = None
        if name not in self._responses:
            raise ValueError(f"no scripted response for {name}")
        scripted = self._responses[name]
        if isinstance(scripted, dict):
            if "raise" in scripted:
                raise RuntimeError(scripted["raise"])
            if "sleep" in scripted:
                await asyncio.sleep(scripted["sleep"])
                return scripted["then"]
        return scripted
