from contextlib import AsyncExitStack, asynccontextmanager
import asyncio
import struct

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import TypeAdapter

from app.bootstrap import build_detector_factory, build_services
from app.config import ROOT, Settings
from app.contracts import (
    ContinuousEvent, ContinuousInputEvent, DetectorFactory, ErrorEvent, InputAudio, ModuleError,
    OutputAudio, PCMInputChunk, PCMOutputChunk, Question, ReadyEvent, SessionEvent,
)
from app.conversation import ContinuousConversation
from app.session import Services, VoiceSession
from app.stream_session import StreamingTurn


CONTINUOUS_INPUT = TypeAdapter(ContinuousInputEvent)


def create_app(settings: Settings | None = None, services: Services | None = None, detector_factory: DetectorFactory | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with AsyncExitStack() as stack:
            client = await stack.enter_async_context(httpx.AsyncClient())
            app.state.services = services or await stack.enter_async_context(build_services(client, settings))
            if settings.stream_audio and settings.server_vad:
                app.state.detector_factory = detector_factory or build_detector_factory(settings)
            yield

    app = FastAPI(title="Wiki Voice", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/capabilities")
    async def capabilities():
        result = {"stream_audio": settings.stream_audio}
        if settings.stream_audio and settings.server_vad:
            result["server_vad"] = True
        return result

    def valid_origin(socket: WebSocket) -> bool:
        origin = socket.headers.get("origin")
        expected = {"http://" + socket.headers.get("host", ""), "https://" + socket.headers.get("host", "")}
        return not origin or origin in expected

    async def send_event(socket: WebSocket, event: SessionEvent):
        if isinstance(event, (OutputAudio, PCMOutputChunk)):
            await socket.send_bytes(event.data)
        else:
            await socket.send_json(event.model_dump(mode="json"))

    @app.websocket("/ws")
    async def conversation(socket: WebSocket):
        if not valid_origin(socket):
            await socket.close(code=1008)
            return
        await socket.accept()
        session = VoiceSession(app.state.services, settings.history_turns, settings.max_question_chars)

        async def emit(event: SessionEvent):
            await send_event(socket, event)

        try:
            await emit(ReadyEvent())
            while True:
                message = await socket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                audio = message.get("bytes")
                try:
                    if audio is not None:
                        if len(audio) > settings.max_audio_bytes:
                            raise ValueError("Audio exceeds configured limit")
                        utterance = InputAudio(data=audio)
                    else:
                        utterance = Question(text=message.get("text") or "")
                except ValueError:
                    await emit(ErrorEvent(message=(
                        "Аудиозапись некорректна или длиннее минуты." if audio is not None
                        else "Не удалось разобрать вопрос. Попробуй ещё раз."
                    )))
                    await session.finish_turn(emit)
                    continue
                await session.process(utterance, emit)
        except (WebSocketDisconnect, RuntimeError):
            return

    @app.websocket("/ws/v2")
    async def streaming_conversation(socket: WebSocket):
        if not settings.stream_audio or not valid_origin(socket):
            await socket.close(code=1008)
            return
        await socket.accept()
        session = VoiceSession(
            app.state.services, settings.history_turns, settings.max_question_chars,
            stream_answer=settings.stream_answer,
        )

        async def emit(event: SessionEvent):
            await send_event(socket, event)

        turn = StreamingTurn(session, emit)
        try:
            await emit(ReadyEvent())
            while True:
                message = await socket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                data = message.get("bytes")
                await turn.handle(data if data is not None else message.get("text") or "")
        except (WebSocketDisconnect, RuntimeError):
            return
        finally:
            await turn.close_stream()

    @app.websocket("/ws/v3")
    async def continuous_conversation(socket: WebSocket):
        if not (settings.stream_audio and settings.server_vad) or not valid_origin(socket):
            await socket.close(code=1008)
            return
        await socket.accept()
        session = VoiceSession(
            app.state.services, settings.history_turns, settings.max_question_chars,
            stream_answer=settings.stream_answer,
        )

        wire_lock = asyncio.Lock()

        async def emit(turn_id: int, event: ContinuousEvent):
            async with wire_lock:
                if isinstance(event, PCMOutputChunk):
                    await socket.send_bytes(struct.pack("!I", turn_id) + event.data)
                else:
                    await socket.send_json({**event.model_dump(mode="json"), "turn_id": turn_id})

        runtime = ContinuousConversation(session, app.state.detector_factory(), emit, barge_in=settings.barge_in_enabled)
        try:
            await emit(0, ReadyEvent())
            while True:
                message = await socket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                data = message.get("bytes")
                try:
                    if data is not None:
                        await runtime.feed(PCMInputChunk(data))
                    else:
                        await runtime.control(CONTINUOUS_INPUT.validate_json(message.get("text") or ""))
                except ValueError:
                    await emit(0, ErrorEvent(message="Некорректное голосовое сообщение."))
                except ModuleError:
                    await emit(0, ErrorEvent(message="Детектор речи недоступен. Начни разговор снова."))
                    await socket.close(code=1011)
                    return
        except (WebSocketDisconnect, RuntimeError):
            return
        finally:
            await runtime.close()

    vendor = ROOT / "node_modules"
    vad = vendor / "@ricky0123" / "vad-web" / "dist"
    ort = vendor / "onnxruntime-web" / "dist"
    if vad.is_dir() and ort.is_dir():
        app.mount("/vendor/vad", StaticFiles(directory=vad), name="vad")
        app.mount("/vendor/ort", StaticFiles(directory=ort), name="ort")
    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
    return app


app = create_app()
