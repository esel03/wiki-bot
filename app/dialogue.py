from app.contracts import (
    Answer, AnswerRequest, Component, DialogueReply, DialogueRequest, KnowledgeSource,
    LanguageModel, Plan, Progress, SearchRequest, SearchResult, Source, require_result,
)


class Dialogue:
    def __init__(self, llm: LanguageModel, knowledge: KnowledgeSource, history_turns: int):
        self.llm = llm
        self.knowledge = knowledge
        self.history_turns = history_turns

    async def respond(self, request: DialogueRequest, progress: Progress) -> DialogueReply:
        context = DialogueRequest(question=request.question, history=request.history[-self.history_turns:])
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
        answer_request = AnswerRequest(question=context.question, history=context.history, pages=found.pages)
        answer = require_result(await self.llm.answer(answer_request), Answer, Component.LLM)
        cited = set(answer.source_ids)
        selected = tuple(page for page in found.pages if page.id in cited)
        if not selected or cited != {page.id for page in selected}:
            return DialogueReply(text="В найденных статьях не удалось подтвердить ответ. Давай уточним вопрос.")
        return DialogueReply(
            text=answer.text,
            sources=tuple(Source(title=page.title, url=page.url) for page in selected),
        )
