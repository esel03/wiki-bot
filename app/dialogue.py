from collections.abc import AsyncGenerator
from contextlib import aclosing

from app.contracts import (
    Answer, AnswerRequest, Component, DialogueReply, DialogueRequest, ErrorCode, KnowledgeSource,
    LanguageModel, ModuleError, Plan, Progress, SearchRequest, SearchResult, Source,
    StreamingLanguageModel, require_result,
)


def cited_sources(answer: Answer, request: AnswerRequest) -> tuple[Source, ...]:
    cited = set(answer.source_ids)
    selected = tuple(page for page in request.pages if page.id in cited)
    if not selected or cited != {page.id for page in selected}:
        return ()
    return tuple(Source(title=page.title, url=page.url) for page in selected)


def unavailable_facts() -> DialogueReply:
    return DialogueReply(text="В найденных статьях не удалось подтвердить ответ. Давай уточним вопрос.")


class Dialogue:
    def __init__(self, llm: LanguageModel, knowledge: KnowledgeSource, history_turns: int):
        self.llm = llm
        self.knowledge = knowledge
        self.history_turns = history_turns

    async def respond(self, request: DialogueRequest, progress: Progress) -> DialogueReply:
        prepared = await self._prepare(request, progress)
        if isinstance(prepared, DialogueReply):
            return prepared
        answer = require_result(await self.llm.answer(prepared), Answer, Component.LLM)
        sources = cited_sources(answer, prepared)
        return DialogueReply(text=answer.text, sources=sources) if sources else unavailable_facts()

    async def stream_reply(self, request: DialogueRequest, progress: Progress) -> AsyncGenerator[DialogueReply, None]:
        if not isinstance(self.llm, StreamingLanguageModel):
            yield await self.respond(request, progress)
            return
        prepared = await self._prepare(request, progress)
        if isinstance(prepared, DialogueReply):
            yield prepared
            return
        # A refusal is accepted only as the sole segment; subsequent malformed
        # segments must not be sent to the synthesizer or recorded in history.
        refused = False
        emitted = False
        async with aclosing(self.llm.stream_answer(prepared)) as stream:
            async for value in stream:
                answer = require_result(value, Answer, Component.LLM)
                if refused or (emitted and not answer.source_ids):
                    raise ModuleError(Component.LLM, ErrorCode.INVALID_RESPONSE)
                if not answer.source_ids:
                    refused = True
                    continue
                sources = cited_sources(answer, prepared)
                if not sources:
                    raise ModuleError(Component.LLM, ErrorCode.INVALID_RESPONSE)
                emitted = True
                yield DialogueReply(text=answer.text, sources=sources)
        if refused:
            yield unavailable_facts()
        elif not emitted:
            raise ModuleError(Component.LLM, ErrorCode.INVALID_RESPONSE)

    async def _prepare(self, request: DialogueRequest, progress: Progress) -> AnswerRequest | DialogueReply:
        context = DialogueRequest(question=request.question, history=request.history[-self.history_turns:], interrupted=request.interrupted)
        await progress("planning")
        plan = require_result(await self.llm.plan(context), Plan, Component.LLM)
        if plan.action != "search":
            return DialogueReply(text=plan.reply)
        await progress("searching")
        found = require_result(
            await self.knowledge.search(SearchRequest(query=plan.query)), SearchResult, Component.KNOWLEDGE,
        )
        if not found.pages:
            return DialogueReply(text="В Википедии ничего подходящего не нашлось. Можешь уточнить вопрос?")
        await progress("answering")
        return AnswerRequest(question=context.question, history=context.history, pages=found.pages, interrupted=context.interrupted)
