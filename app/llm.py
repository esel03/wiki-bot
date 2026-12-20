"""GigaChat 4 served by llama.cpp; the dialogue sees only LanguageModel contracts."""
import json
from typing import TypeVar

import httpx
from pydantic import BaseModel

from app.config import Settings
from app.contracts import (
    Answer, AnswerRequest, Component, DialogueRequest, ErrorCode, ModuleError,
    Plan, PromptProvider, PromptStage, require_result,
)
from app.provider_http import http_boundary

Result = TypeVar("Result", bound=BaseModel)


class LlamaCpp:
    def __init__(self, client: httpx.AsyncClient, settings: Settings, prompts: PromptProvider):
        self.client = client
        self.settings = settings
        self.prompts = prompts

    async def plan(self, request: DialogueRequest) -> Plan:
        return await self._run("plan", Plan, request)

    async def answer(self, request: AnswerRequest) -> Answer:
        return await self._run("answer", Answer, request)

    async def _run(
        self, stage: PromptStage, schema: type[Result], request: DialogueRequest,
    ) -> Result:
        instructions = require_result(self.prompts.load(stage), str, Component.PROMPTS)
        if not instructions.strip():
            raise ModuleError(Component.PROMPTS, ErrorCode.INVALID_RESPONSE)
        data = {
            "history": [turn.model_dump(mode="json") for turn in request.history],
            "question": request.question.text,
            "pages": [page.model_dump(mode="json") for page in request.pages]
            if isinstance(request, AnswerRequest) else [],
        }
        with http_boundary(Component.LLM):
            response = await self.client.post(
                f"{self.settings.llm_api_url.rstrip('/')}/chat/completions",
                json={
                    "model": self.settings.llm_model,
                    "messages": [
                        {"role": "system", "content": instructions},
                        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
                    ],
                    "chat_template_kwargs": {"reasoning": False},
                    "response_format": {"type": "json_object", "schema": schema.model_json_schema()},
                    "temperature": 0.1,
                    "max_tokens": 512,
                    "stream": False,
                },
                timeout=self.settings.llm_timeout,
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise ModuleError(Component.LLM, ErrorCode.INVALID_RESPONSE)
            return schema.model_validate_json(choice["message"]["content"])
