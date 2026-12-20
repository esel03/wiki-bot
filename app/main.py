from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from app.bootstrap import build_services
from app.config import ROOT, Settings
from app.contracts import ErrorEvent, InputAudio, OutputAudio, Question, ReadyEvent, SessionEvent
from app.session import Services, VoiceSession


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient() as client:
            app.state.services = services or build_services(client, settings)
            yield

    app = FastAPI(title="Wiki Voice", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.websocket("/ws")
    async def conversation(socket: WebSocket):
        origin = socket.headers.get("origin")
        expected = {"http://" + socket.headers.get("host", ""), "https://" + socket.headers.get("host", "")}
        if origin and origin not in expected:
            await socket.close(code=1008)
            return
        await socket.accept()
        session = VoiceSession(app.state.services, settings.history_turns, settings.max_question_chars)

        async def emit(event: SessionEvent):
            if isinstance(event, OutputAudio):
                await socket.send_bytes(event.data)
            else:
                await socket.send_json(event.model_dump(mode="json"))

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

    vendor = ROOT / "node_modules"
    vad = vendor / "@ricky0123" / "vad-web" / "dist"
    ort = vendor / "onnxruntime-web" / "dist"
    if vad.is_dir() and ort.is_dir():
        app.mount("/vendor/vad", StaticFiles(directory=vad), name="vad")
        app.mount("/vendor/ort", StaticFiles(directory=ort), name="ort")
    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
    return app


app = create_app()
