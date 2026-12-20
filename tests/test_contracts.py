import io
import json
import unittest
import wave

import httpx
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.contracts import (
    Answer, AnswerRequest, Component, DialogueReply, DialogueRequest, ErrorCode, InputAudio,
    ModuleError, OutputAudio, Page, Plan, Question, SearchRequest, SearchResult, Source,
    SpeechRequest, Transcript, Turn,
)
from app.dialogue import Dialogue
from app.llm import LlamaCpp
from app.main import create_app
from app.session import Services
from app.stt import MLXRecognizer
from app.tts import MLXSynthesizer
from app.wikipedia import Wikipedia


def wav(sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(b"\x00\x00" * 100)
    return buffer.getvalue()


PAGE = Page(
    id=1, title="Юрий Гагарин", url="https://ru.wikipedia.org/wiki/Гагарин",
    excerpt="Юрий Гагарин полетел в космос 12 апреля 1961 года.",
)
QUESTION = Question(text="Кто полетел в космос?")
REQUEST = DialogueRequest(question=QUESTION, history=())


class DataContracts(unittest.TestCase):
    def test_audio_formats(self):
        self.assertEqual(InputAudio(wav(16000)).data, wav(16000))
        self.assertEqual(OutputAudio(wav(24000)).data, wav(24000))
        for constructor, data in (
            (InputAudio, wav(24000)), (OutputAudio, wav(16000)),
            (InputAudio, b"garbage"), (OutputAudio, b"RIFF"),
            (InputAudio, wav(16000)[:-1]),
        ):
            with self.subTest(constructor=constructor.__name__, size=len(data)):
                with self.assertRaises(ValueError):
                    constructor(data)

    def test_strict_data_and_invariants(self):
        self.assertEqual(Question(text="  Вопрос?  ").text, "Вопрос?")
        self.assertEqual(Transcript(text="  ").text, "")
        for construct in (
            lambda: Question(text="   "),
            lambda: Question(text=123),
            lambda: Question(text="x" * 2001),
            lambda: Question(text="x", unexpected=True),
            lambda: Plan(action="search", query="", reply=""),
            lambda: Plan(action="off_topic", query="Гагарин", reply="Нет"),
            lambda: Plan(action="search", query="Гагарин", reply="Факт"),
            lambda: Answer(text="", source_ids=()),
            lambda: Answer(text="Ответ", source_ids=(1, 1)),
            lambda: Answer(text="Ответ", source_ids=(-1,)),
            lambda: SearchResult(pages=(PAGE, PAGE)),
            lambda: Source(title="Подмена", url="javascript:alert(1)"),
            lambda: Settings(history_turns=0),
        ):
            with self.subTest(construct=construct):
                with self.assertRaises(ValidationError):
                    construct()
        question = Question(text="Вопрос?")
        with self.assertRaises(ValidationError):
            question.text = "Изменение"

    def test_llama_json_shape_is_compatible(self):
        plan = Plan.model_validate_json('{"action":"search","query":"Гагарин","reply":""}')
        answer = Answer.model_validate_json('{"text":"Гагарин","source_ids":[1]}')
        self.assertEqual(plan.query, "Гагарин")
        self.assertEqual(answer.source_ids, (1,))
        self.assertEqual(answer.model_dump(mode="json"), {"text": "Гагарин", "source_ids": [1]})
        for schema in (Plan.model_json_schema(), Answer.model_json_schema()):
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(set(schema["required"]), set(schema["properties"]))


class ProviderContracts(unittest.IsolatedAsyncioTestCase):
    async def test_mlx_returns_contract_objects(self):
        def handler(request):
            if request.url.path.endswith("transcriptions"):
                self.assertIn(b"question.wav", request.content)
                return httpx.Response(200, json={"text": "  Гагарин  "})
            self.assertEqual(json.loads(request.content)["input"], "Гагарин")
            return httpx.Response(200, content=wav(24000))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            settings = Settings()
            self.assertEqual(
                await MLXRecognizer(client, settings).transcribe(InputAudio(wav(16000))),
                Transcript(text="Гагарин"),
            )
            self.assertEqual(
                await MLXSynthesizer(client, settings).synthesize(SpeechRequest(text="Гагарин")),
                OutputAudio(wav(24000)),
            )

    async def test_mlx_failures_are_standardized(self):
        for response, code in (
            (httpx.Response(200, json={"text": 42}), ErrorCode.INVALID_RESPONSE),
            (httpx.Response(403), ErrorCode.ACCESS_DENIED),
            (httpx.Response(500), ErrorCode.UNAVAILABLE),
        ):
            with self.subTest(code=code):
                async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response)) as client:
                    with self.assertRaises(ModuleError) as caught:
                        await MLXRecognizer(client, Settings()).transcribe(InputAudio(wav(16000)))
                    self.assertEqual((caught.exception.component, caught.exception.code), (Component.STT, code))

        def timeout(request):
            raise httpx.ReadTimeout("Тест", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(timeout)) as client:
            with self.assertRaises(ModuleError) as caught:
                await MLXSynthesizer(client, Settings()).synthesize(SpeechRequest(text="Тест"))
            self.assertEqual(caught.exception.code, ErrorCode.TIMEOUT)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=wav(16000)))
        ) as client:
            with self.assertRaises(ModuleError) as caught:
                await MLXSynthesizer(client, Settings()).synthesize(SpeechRequest(text="Тест"))
            self.assertEqual(caught.exception.code, ErrorCode.INVALID_RESPONSE)

    async def test_wikipedia_maps_external_results(self):
        def handler(request):
            if request.url.params.get("list") == "search":
                self.assertEqual(request.url.params["srsearch"], "Гагарин")
                return httpx.Response(200, json={"query": {"search": [{"pageid": 1}]}})
            return httpx.Response(200, json={"query": {"pages": [{
                "pageid": 1, "title": PAGE.title, "fullurl": PAGE.url, "extract": PAGE.excerpt,
            }]}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await Wikipedia(client, Settings()).search(SearchRequest(query="Гагарин"))
            self.assertEqual(result, SearchResult(pages=(PAGE,)))

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"query": {"search": []}}))
        ) as client:
            self.assertEqual(await Wikipedia(client, Settings()).search(SearchRequest(query="Гагарин")), SearchResult(pages=()))

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"query": {"bad": []}}))
        ) as client:
            with self.assertRaises(ModuleError) as caught:
                await Wikipedia(client, Settings()).search(SearchRequest(query="Гагарин"))
            self.assertEqual(caught.exception.code, ErrorCode.INVALID_RESPONSE)

    async def test_llama_cpp_serializes_contract_without_provider_leak(self):
        class Prompts:
            def load(self, stage):
                return stage

        def handler(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], "gigachat4")
            self.assertFalse(payload["chat_template_kwargs"]["reasoning"])
            stage, data = payload["messages"]
            self.assertEqual(stage["role"], "system")
            user = json.loads(data["content"])
            self.assertEqual(user["question"], QUESTION.text)
            self.assertEqual(set(user), {"history", "question", "pages"})
            if stage["content"] == "plan":
                result = {"action": "search", "query": "Гагарин", "reply": ""}
            else:
                self.assertEqual(user["pages"][0]["id"], 1)
                result = {"text": "Юрий Гагарин", "source_ids": [1]}
            self.assertEqual(set(result), set(payload["response_format"]["schema"]["required"]))
            return httpx.Response(200, json={"choices": [{
                "message": {"content": json.dumps(result)}, "finish_reason": "stop",
            }]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            llm = LlamaCpp(client, Settings(), Prompts())
            self.assertEqual((await llm.plan(REQUEST)).query, "Гагарин")
            answer = await llm.answer(AnswerRequest(question=QUESTION, history=(), pages=(PAGE,)))
            self.assertEqual(answer.source_ids, (1,))

    async def test_llama_cpp_invalid_output_is_contract_error(self):
        class Prompts:
            def load(self, stage):
                return stage

        responses = (
            httpx.Response(200, json={"choices": []}),
            httpx.Response(200, json={"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}),
            httpx.Response(200, json={"choices": [{"message": {"content": "{}"}, "finish_reason": "length"}]}),
        )
        for response in responses:
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response)) as client:
                with self.assertRaises(ModuleError) as caught:
                    await LlamaCpp(client, Settings(), Prompts()).plan(REQUEST)
                self.assertEqual(caught.exception.code, ErrorCode.INVALID_RESPONSE)


class FakeLLM:
    requests: list[DialogueRequest]

    def __init__(self):
        self.requests = []

    async def plan(self, request: DialogueRequest) -> Plan:
        self.requests.append(request)
        if request.question.text == "Борщ?":
            return Plan(action="off_topic", query="", reply="Давай вернёмся к космосу.")
        return Plan(action="search", query="Гагарин", reply="")

    async def answer(self, request: AnswerRequest) -> Answer:
        self.assert_pages(request.pages)
        return Answer(text="Юрий Гагарин", source_ids=(1,))

    @staticmethod
    def assert_pages(pages):
        assert pages == (PAGE,)


class FakeWiki:
    def __init__(self):
        self.calls = 0

    async def search(self, request: SearchRequest) -> SearchResult:
        self.calls += 1
        return SearchResult(pages=(PAGE,))


class FakeSTT:
    async def transcribe(self, audio: InputAudio) -> Transcript:
        return Transcript(text=QUESTION.text)


class FakeTTS:
    async def synthesize(self, request: SpeechRequest) -> OutputAudio:
        if request.text.startswith("Давай"):
            raise ModuleError(Component.TTS, ErrorCode.TIMEOUT)
        return OutputAudio(wav(24000))


class IntegrationContracts(unittest.TestCase):
    def test_swap_providers_without_transport_changes(self):
        llm, wiki = FakeLLM(), FakeWiki()
        app = create_app(services=Services(FakeSTT(), FakeTTS(), Dialogue(llm, wiki, 12)))

        def turn(socket):
            events = []
            while True:
                message = socket.receive()
                if message.get("bytes") is not None:
                    events.append(message["bytes"])
                else:
                    event = json.loads(message["text"])
                    events.append(event)
                    if event["type"] == "turn_done":
                        return events

        with TestClient(app) as client:
            with client.websocket_connect("/ws") as socket:
                self.assertEqual(socket.receive_json(), {"type": "ready"})
                socket.send_bytes(wav(16000))
                first = turn(socket)
                self.assertEqual(first, [
                    {"type": "status", "state": "transcribing"},
                    {"type": "transcript", "text": QUESTION.text},
                    {"type": "status", "state": "planning"},
                    {"type": "status", "state": "searching"},
                    {"type": "status", "state": "answering"},
                    {"type": "answer", "text": "Юрий Гагарин", "sources": [{"title": PAGE.title, "url": PAGE.url}]},
                    {"type": "status", "state": "synthesizing"},
                    wav(24000),
                    {"type": "status", "state": "ready"},
                    {"type": "turn_done"},
                ])
                socket.send_text("Борщ?")
                second = turn(socket)
                self.assertEqual(wiki.calls, 1)
                self.assertEqual(llm.requests[1].history, (Turn(question=QUESTION.text, answer="Юрий Гагарин"),))
                self.assertIn({"type": "error", "message": "Не удалось озвучить ответ. Текст доступен выше."}, second)
                socket.send_bytes(b"not wav")
                self.assertEqual(turn(socket)[0]["type"], "error")
                socket.send_text("Когда?")
                self.assertIn(wav(24000), turn(socket))
                self.assertEqual(len(llm.requests[2].history), 2)

            with client.websocket_connect("/ws") as socket:
                socket.receive_json()
                socket.send_text("Когда?")
                turn(socket)
                self.assertEqual(llm.requests[-1].history, ())


class DialogueContracts(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_bad_provider_return_and_unknown_source(self):
        async def progress(state):
            pass

        class BadWiki:
            async def search(self, request):
                return [PAGE]

        with self.assertRaises(ModuleError) as caught:
            await Dialogue(FakeLLM(), BadWiki(), 12).respond(REQUEST, progress)
        self.assertEqual(caught.exception.code, ErrorCode.INVALID_RESPONSE)

        class UnknownCitationLLM(FakeLLM):
            async def answer(self, request):
                return Answer(text="Неподтверждено.", source_ids=(99,))

        result = await Dialogue(UnknownCitationLLM(), FakeWiki(), 12).respond(REQUEST, progress)
        self.assertIsInstance(result, DialogueReply)
        self.assertEqual(result.sources, ())
        self.assertIn("не удалось подтвердить", result.text)


if __name__ == "__main__":
    unittest.main()
