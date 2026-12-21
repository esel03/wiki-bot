"""GigaChat 4 served by llama.cpp; the dialogue sees only LanguageModel contracts."""
import json
import re
from collections.abc import AsyncGenerator
from typing import Annotated, TypeVar

import httpx
from pydantic import BaseModel, Field

from app.config import Settings
from app.contracts import (
    Answer, AnswerRequest, Component, ContractModel, DialogueRequest, ErrorCode,
    MAX_ANSWER_FRAGMENTS, ModuleError, Plan, PromptProvider, PromptStage, require_result,
)
from app.provider_http import http_boundary

Result = TypeVar("Result", bound=BaseModel)


class AnswerSegments(ContractModel):
    segments: Annotated[tuple[Answer, ...], Field(min_length=1, max_length=MAX_ANSWER_FRAGMENTS)]


class SegmentDecoder:
    """Decode only complete objects from the schema-constrained JSON array."""

    def __init__(self):
        self.buffer = ""
        self.decoded: list[Answer] = []

    def feed(self, delta: str) -> list[Answer]:
        self.buffer += delta
        if len(self.buffer) > 16000:
            raise ValueError("Oversized streaming answer")
        prefix = re.match(r'\s*\{\s*"segments"\s*:\s*\[\s*', self.buffer)
        if not prefix:
            return []
        position = prefix.end()
        parsed = []
        while position < len(self.buffer) and self.buffer[position] == "{":
            try:
                _, end = json.JSONDecoder().raw_decode(self.buffer, position)
            except json.JSONDecodeError:
                break
            parsed.append(Answer.model_validate_json(self.buffer[position:end]))
            if len(parsed) > MAX_ANSWER_FRAGMENTS:
                raise ValueError("Too many answer fragments")
            position = end
            separator = re.match(r"\s*,\s*", self.buffer[position:])
            if not separator:
                break
            position += separator.end()
        new = parsed[len(self.decoded):]
        self.decoded = parsed
        return new

    def finish(self):
        result = AnswerSegments.model_validate_json(self.buffer)
        if tuple(self.decoded) != result.segments:
            raise ValueError("Incomplete streaming answer")


class LlamaCpp:
    def __init__(self, client: httpx.AsyncClient, settings: Settings, prompts: PromptProvider):
        self.client = client
        self.settings = settings
        self.prompts = prompts

    async def plan(self, request: DialogueRequest) -> Plan:
        return await self._run("plan", Plan, request)

    async def answer(self, request: AnswerRequest) -> Answer:
        return await self._run("answer", Answer, request)

    async def stream_answer(self, request: AnswerRequest) -> AsyncGenerator[Answer, None]:
        payload = self._payload("answer_stream", AnswerSegments, request, stream=True)
        decoder = SegmentDecoder()
        stopped = False
        done = False
        with http_boundary(Component.LLM):
            async with self.client.stream(
                "POST", f"{self.settings.llm_api_url.rstrip('/')}/chat/completions",
                json=payload, timeout=self.settings.llm_timeout,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    for choice in json.loads(data)["choices"]:
                        if stopped:
                            raise ValueError("Data after final completion")
                        content = choice["delta"].get("content")
                        if content is not None:
                            if not isinstance(content, str):
                                raise ValueError("Invalid LLM delta")
                            for fragment in decoder.feed(content):
                                yield fragment
                        reason = choice.get("finish_reason")
                        if reason is not None:
                            if reason != "stop":
                                raise ValueError("LLM did not finish normally")
                            stopped = True
            if not stopped or not done:
                raise ValueError("Interrupted LLM stream")
            decoder.finish()

    async def _run(
        self, stage: PromptStage, schema: type[Result], request: DialogueRequest,
    ) -> Result:
        payload = self._payload(stage, schema, request, stream=False)
        with http_boundary(Component.LLM):
            response = await self.client.post(
                f"{self.settings.llm_api_url.rstrip('/')}/chat/completions",
                json=payload, timeout=self.settings.llm_timeout,
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise ModuleError(Component.LLM, ErrorCode.INVALID_RESPONSE)
            return schema.model_validate_json(choice["message"]["content"])

    def _payload(self, stage: PromptStage, schema: type[Result], request: DialogueRequest, *, stream: bool) -> dict:
        instructions = require_result(self.prompts.load(stage), str, Component.PROMPTS)
        if not instructions.strip():
            raise ModuleError(Component.PROMPTS, ErrorCode.INVALID_RESPONSE)
        data = {
            "history": [turn.model_dump(mode="json") for turn in request.history],
            "question": request.question.text,
            "pages": [page.model_dump(mode="json") for page in request.pages]
            if isinstance(request, AnswerRequest) else [],
        }
        if request.interrupted is not None:
            data["interrupted"] = request.interrupted.model_dump(mode="json")
        return {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ],
            "chat_template_kwargs": {"reasoning": False},
            "response_format": {"type": "json_object", "schema": schema.model_json_schema()},
            "temperature": 0.1,
            "max_tokens": 512,
            "stream": stream,
        }
