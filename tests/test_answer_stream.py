import asyncio
import json
import unittest

import httpx

from app.config import Settings
from app.contracts import (
    Answer, AnswerEvent, AnswerRequest, AudioEndEvent, AudioStartEvent, Component,
    DialogueReply, ErrorCode, ErrorEvent, ModuleError, Page, PCMOutputChunk,
    Plan, Question, SearchResult, Source, TurnDoneEvent,
)
from app.dialogue import Dialogue
from app.llm import LlamaCpp
from app.session import Services, VoiceSession

PAGE = Page(id=1, title="Гагарин", url="https://ru.wikipedia.org/wiki/Гагарин", excerpt="Полёт состоялся в 1961 году.")
SOURCE = Source(title=PAGE.title, url=PAGE.url)
QUESTION = Question(text="Расскажи о полёте Гагарина.")
REQUEST = AnswerRequest(question=QUESTION, history=(), pages=(PAGE,))
FIRST = Answer(text="Гагарин полетел в космос в 1961 году.", source_ids=(1,))
SECOND = Answer(text="Это был первый полёт человека в космос.", source_ids=(1,))


def sse(content=None, reason=None):
    delta = {} if content is None else {"content": content}
    return ("data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": reason}]}, ensure_ascii=False) + "\n\n").encode()


class ByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.read = 0

    async def __aiter__(self):
        for chunk in self.chunks:
            self.read += 1
            yield chunk


class PromptStub:
    def load(self, stage):
        return stage


class LLMStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_complete_fragment_arrives_before_next_delta(self):
        first = FIRST.model_dump_json()
        second = SECOND.model_dump_json()
        wire = ByteStream([
            sse('{"seg'), sse('ments": [' + first[:15]), sse(first[15:]),
            sse(', ' + second + ']}'), sse(reason="stop"), b"data: [DONE]\n\n",
        ])

        def handler(request):
            payload = json.loads(request.content)
            self.assertTrue(payload["stream"])
            self.assertEqual(payload["messages"][0]["content"], "answer_stream")
            return httpx.Response(200, stream=wire)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            stream = LlamaCpp(client, Settings(), PromptStub()).stream_answer(REQUEST)
            self.assertEqual(await anext(stream), FIRST)
            self.assertEqual(wire.read, 3)
            self.assertEqual([fragment async for fragment in stream], [SECOND])

    async def test_truncated_or_unfinished_stream_is_not_committed(self):
        for ending in ([b"data: [DONE]\n\n"], [sse(reason="length"), b"data: [DONE]\n\n"], [sse(reason="stop")]):
            wire = ByteStream([sse('{"segments":[' + FIRST.model_dump_json() + ']}')] + ending)
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=wire))) as client:
                stream = LlamaCpp(client, Settings(), PromptStub()).stream_answer(REQUEST)
                self.assertEqual(await anext(stream), FIRST)
                with self.assertRaises(ModuleError) as caught:
                    await anext(stream)
                self.assertEqual(caught.exception.code, ErrorCode.INVALID_RESPONSE)


class FakeKnowledge:
    async def search(self, request):
        return SearchResult(pages=(PAGE,))


class FakeLLM:
    def __init__(self, fragments, first_audio=None):
        self.fragments = fragments
        self.first_audio = first_audio
        self.requests = []

    async def plan(self, request):
        self.requests.append(request)
        return Plan(action="search", query="Гагарин", reply="")

    async def answer(self, request):
        return FIRST

    async def stream_answer(self, request):
        for index, value in enumerate(self.fragments):
            if index and self.first_audio:
                await self.first_audio.wait()
            yield value


class FakeTTS:
    def __init__(self, fail=False):
        self.requests = []
        self.fail = fail

    async def synthesize(self, request):
        raise AssertionError("Expected streamed audio")

    async def stream(self, request):
        self.requests.append(request.text)
        if self.fail:
            raise ModuleError(Component.TTS, ErrorCode.UNAVAILABLE)
        yield PCMOutputChunk(b"\x00\x00")


class SessionStreamTests(unittest.IsolatedAsyncioTestCase):
    async def run_turn(self, llm, tts, *, first_audio=None, enabled=True):
        session = VoiceSession(Services(None, tts, Dialogue(llm, FakeKnowledge(), 12)), 12, 2000, stream_answer=enabled)
        events = []

        async def emit(event):
            events.append(event)
            if isinstance(event, PCMOutputChunk) and first_audio:
                first_audio.set()

        await asyncio.wait_for(session.process(QUESTION, emit, stream_audio=True), 2)
        return session, events

    async def test_tts_starts_while_llm_is_waiting_to_generate_second_phrase(self):
        first_audio = asyncio.Event()
        llm = FakeLLM([FIRST, SECOND], first_audio)
        tts = FakeTTS()
        session, events = await self.run_turn(llm, tts, first_audio=first_audio)
        self.assertEqual(tts.requests, [FIRST.text, SECOND.text])
        final = next(event for event in events if isinstance(event, AnswerEvent))
        self.assertEqual(final.text, f"{FIRST.text} {SECOND.text}")
        self.assertEqual(final.sources, (SOURCE,))
        self.assertLess(next(i for i, e in enumerate(events) if isinstance(e, PCMOutputChunk)), events.index(final))
        self.assertEqual(sum(isinstance(e, AudioStartEvent) for e in events), 1)
        self.assertEqual(sum(isinstance(e, AudioEndEvent) for e in events), 1)
        self.assertEqual(session._history[-1].answer, final.text)

    async def test_bad_source_is_never_spoken_and_partial_answer_is_not_stored(self):
        llm = FakeLLM([FIRST, Answer(text="Неверная ссылка.", source_ids=(999,))])
        tts = FakeTTS()
        session, events = await self.run_turn(llm, tts)
        self.assertEqual(tts.requests, [FIRST.text])
        self.assertFalse(any(isinstance(event, AnswerEvent) for event in events))
        self.assertFalse(session._history)
        self.assertTrue(any(isinstance(event, ErrorEvent) for event in events))
        self.assertIsInstance(events[-1], TurnDoneEvent)

    async def test_tts_failure_still_finishes_and_saves_text(self):
        llm = FakeLLM([FIRST, SECOND])
        tts = FakeTTS(fail=True)
        session, events = await self.run_turn(llm, tts)
        reply = next(event for event in events if isinstance(event, AnswerEvent))
        self.assertEqual(session._history[-1].answer, reply.text)
        self.assertIn(SECOND.text, reply.text)
        self.assertTrue(any(isinstance(event, ErrorEvent) for event in events))
        self.assertEqual(tts.requests, [FIRST.text])

    async def test_disabled_flag_uses_original_complete_answer(self):
        llm = FakeLLM([FIRST, SECOND])
        tts = FakeTTS()
        _, events = await self.run_turn(llm, tts, enabled=False)
        self.assertEqual(tts.requests, [FIRST.text])
        self.assertLess(next(i for i, e in enumerate(events) if isinstance(e, AnswerEvent)), next(i for i, e in enumerate(events) if isinstance(e, PCMOutputChunk)))
