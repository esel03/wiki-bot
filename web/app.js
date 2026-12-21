const $ = (id) => document.getElementById(id);
const labels = {
  idle: ["Начнём разговор?", "Задай вопрос голосом и узнай больше из Википедии."],
  connecting: ["Подключаюсь…", "Подготавливаю микрофон."],
  listening: ["Слушаю тебя", "Говори свободно. Я дождусь окончания фразы."],
  voice: ["Слышу тебя", "Продолжай, если ещё не закончил."],
  transcribing: ["Распознаю вопрос", "Преобразую речь в текст."],
  planning: ["Понимаю вопрос", "Учитываю наш разговор."],
  searching: ["Ищу в Википедии", "Подбираю подходящие статьи."],
  answering: ["Готовлю ответ", "Опираюсь на найденные источники."],
  synthesizing: ["Готовлю голос", "Озвучиваю ответ."],
  speaking: ["Отвечаю", "После ответа снова включится микрофон."],
  text: ["Готов к вопросу", "Напиши вопрос в поле ниже."],
};

let session = null;
let legacyVAD;

function loadLegacyVAD() {
  if (!legacyVAD) {
    legacyVAD = (async () => {
      for (const url of ["/vendor/ort/ort.wasm.min.js", "/vendor/vad/bundle.min.js"]) {
        await new Promise((resolve, reject) => {
          const script = document.createElement("script");
          script.src = url;
          script.onload = resolve;
          script.onerror = reject;
          document.head.append(script);
        });
      }
    })().catch((error) => { legacyVAD = null; throw error; });
  }
  return legacyVAD;
}

function state(name) {
  $("status").textContent = labels[name][0];
  $("description").textContent = labels[name][1];
  $("orb").dataset.state = name;
}

function notice(text = "") { $("notice").textContent = text; }

function addMessage(role, text, sources = []) {
  $("messages").querySelector(".empty")?.remove();
  const element = document.createElement("article");
  element.className = "message";
  const label = document.createElement("small");
  label.textContent = role;
  const content = document.createElement("p");
  content.textContent = text;
  element.append(label, content);
  if (sources.length) {
    const links = document.createElement("div");
    links.className = "sources";
    for (const source of sources) {
      const link = document.createElement("a");
      link.textContent = source.title;
      link.href = source.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      links.append(link);
    }
    element.append(links);
  }
  $("messages").append(element);
  $("messages").scrollTop = $("messages").scrollHeight;
  return element;
}

function encodeWav(samples) {
  const data = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(data);
  const ascii = (pos, str) => [...str].forEach((ch, index) => view.setUint8(pos + index, ch.charCodeAt(0)));
  ascii(0, "RIFF"); view.setUint32(4, data.byteLength - 8, true);
  ascii(8, "WAVE"); ascii(12, "fmt "); view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true); view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  ascii(36, "data"); view.setUint32(40, samples.length * 2, true);
  samples.forEach((value, i) => {
    const sample = Math.max(-1, Math.min(1, value));
    view.setInt16(44 + i * 2, sample < 0 ? sample * 32768 : sample * 32767, true);
  });
  return data;
}

function enableInput(enabled) {
  $("question").disabled = !enabled;
  $("send").disabled = !enabled;
}

async function startListening(current) {
  if (session !== current) return;
  if (current.vad) {
    try {
      await current.vad.start();
      if (session !== current) {
        await current.vad.destroy();
        return;
      }
    } catch (error) {
      try { await current.vad.destroy(); } catch {}
      current.vad = null;
      notice("Микрофон недоступен. Можно задать вопрос текстом.");
    }
  }
  if (session !== current) return;
  current.busy = false;
  current.preRoll = [];
  current.capturing = false;
  $("partial").textContent = "";
  enableInput(true);
  state(current.vad ? "listening" : "text");
}

async function submit(current, data) {
  if (session !== current || current.busy || current.socket.readyState !== WebSocket.OPEN) return;
  current.busy = true;
  enableInput(false);
  notice();
  state(typeof data === "string" ? "planning" : "transcribing");
  try {
    await current.vad?.pause();
    if (session === current) {
      current.socket.send(current.streaming && typeof data === "string"
        ? JSON.stringify({ type: "question", text: data }) : data);
    }
  } catch (error) {
    if (session === current) await end("Не удалось отправить вопрос. Начни разговор снова.");
  }
}

function play(current, blob) {
  state("speaking");
  $("skip").hidden = false;
  return new Promise((resolve) => {
    const url = URL.createObjectURL(blob);
    const audio = current.audio;
    function done() {
      audio.onended = audio.onerror = null;
      audio.pause();
      audio.removeAttribute("src");
      URL.revokeObjectURL(url);
      current.stopPlayback = null;
      $("skip").hidden = true;
      audio.hidden = true;
      resolve();
    }
    current.stopPlayback = done;
    audio.onended = done;
    audio.onerror = () => { notice("Аудиозапись не удалось воспроизвести."); done(); };
    audio.src = url;
    audio.play().catch(() => {
      if (current.stopPlayback === done) {
        notice("Нажми воспроизведение, чтобы услышать ответ.");
        audio.hidden = false;
      }
    });
  });
}

// A v2 utterance uses raw PCM16 frames. Keep 500 ms of pre-roll so
// the beginning of a word is preserved when Silero confirms speech.
function pcmFrame(samples) {
  const view = new DataView(new ArrayBuffer(samples.length * 2));
  samples.forEach((value, i) => {
    const sample = Math.max(-1, Math.min(1, value));
    view.setInt16(i * 2, sample < 0 ? sample * 32768 : sample * 32767, true);
  });
  return new Uint8Array(view.buffer);
}

function flushCapture(current) {
  if (!current.pendingBytes) return;
  const data = new Uint8Array(current.pendingBytes);
  let offset = 0;
  for (const frame of current.pending) {
    data.set(frame, offset);
    offset += frame.length;
  }
  current.pending = [];
  current.pendingBytes = 0;
  if (current.socket.readyState === WebSocket.OPEN) current.socket.send(data);
}

function captureFrame(current, samples) {
  if (session !== current || current.busy || !current.streaming) return;
  const frame = pcmFrame(samples);
  if (!current.capturing) {
    current.preRoll.push(frame);
    // Silero v5 frames are 512 samples at 16 kHz.
    while (current.preRoll.length > 16) current.preRoll.shift();
    return;
  }
  if (current.overflow) return;
  current.capturedBytes += frame.length;
  if (current.capturedBytes > 1920000) {
    current.overflow = true;
    return;
  }
  current.pending.push(frame);
  current.pendingBytes += frame.length;
  if (current.pendingBytes >= 16000) flushCapture(current);
}

function beginCapture(current) {
  if (session !== current || current.busy) return;
  state("voice");
  if (!current.streaming || current.capturing || current.socket.readyState !== WebSocket.OPEN) return;
  current.capturing = true;
  current.overflow = false;
  current.pending = current.preRoll;
  current.pendingBytes = current.pending.reduce((size, frame) => size + frame.length, 0);
  current.capturedBytes = current.pendingBytes;
  current.preRoll = [];
  enableInput(false);
  current.socket.send(JSON.stringify({ type: "speech_start" }));
  flushCapture(current);
}

async function finishCapture(current, cancel = false) {
  if (session !== current || !current.capturing) return;
  current.busy = true;
  current.capturing = false;
  enableInput(false);
  if (current.overflow) cancel = true;
  state("transcribing");
  if (!cancel) flushCapture(current);
  try {
    await current.vad?.pause();
    if (session === current) current.socket.send(JSON.stringify({
      type: cancel ? "speech_cancel" : "speech_end",
    }));
  } catch {
    if (session === current) await end("Не удалось отправить вопрос. Начни разговор снова.");
  }
}

// Schedule consecutive PCM buffers on one AudioContext clock.
function beginPCM(current, event) {
  const audio = current.context;
  if (!audio || event.sample_rate !== 24000 || event.channels !== 1 || event.format !== "pcm_s16le") {
    notice("Формат звука не поддерживается.");
    return;
  }
  const playback = { sources: new Set(), next: audio.currentTime + 0.08, ended: false, skipped: false,
    turnId: current.turnId, segments: new Map(), segment: null, finished: false };
  current.pcm = playback;
  current.playback = new Promise((resolve) => { playback.resolve = resolve; });
  playback.finish = () => {
    if (playback.ended && !playback.sources.size && !playback.finished) {
      playback.finished = true;
      $("skip").hidden = true;
      current.stopPlayback = null;
      playback.resolve();
      if (current.serverVAD) completeV3(current);
    }
  };
  current.stopPlayback = () => {
    playback.skipped = true;
    for (const source of playback.sources) {
      try { source.stop(); } catch {}
    }
    playback.sources.clear();
    playback.ended = true;
    playback.finish();
  };
}

function playPCM(current, data) {
  const playback = current.pcm;
  if (!playback || playback.skipped || !data.byteLength || data.byteLength % 2) return;
  const context = current.context;
  const values = new DataView(data);
  const buffer = context.createBuffer(1, data.byteLength / 2, 24000);
  const samples = buffer.getChannelData(0);
  for (let i = 0; i < samples.length; i++) samples[i] = values.getInt16(i * 2, true) / 32768;
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  playback.sources.add(source);
  const segment = playback.segment;
  if (segment) segment.pending += 1;
  const start = Math.max(playback.next, context.currentTime + 0.01);
  playback.next = start + buffer.duration;
  source.onended = () => {
    playback.sources.delete(source);
    source.disconnect();
    if (segment) {
      segment.pending -= 1;
      acknowledgeSegment(current, playback, segment);
    }
    playback.finish();
  };
  source.start(start);
  state("speaking");
  if (current.serverVAD) $("description").textContent = "Можешь перебить меня новым вопросом.";
  $("skip").hidden = false;
}

async function start() {
  const current = { socket: null, vad: null, busy: true, playback: Promise.resolve(),
    audio: $("audio"), preRoll: [], capturing: false, streaming: false, serverVAD: false, turnId: 0 };
  session = current;
  try {
    current.context = new AudioContext();
    current.context.resume().catch(() => {});
  } catch {}
  $("toggle").textContent = "Завершить разговор";
  $("messages").replaceChildren();
  notice();
  state("connecting");
  try {
    const response = await fetch("/capabilities", { cache: "no-store" });
    if (response.ok) {
      const capabilities = await response.json();
      current.streaming = Boolean(capabilities.stream_audio && current.context);
      current.serverVAD = Boolean(current.streaming && capabilities.server_vad);
    }
  } catch {}
  if (session !== current) return;
  const version = current.serverVAD ? "/v3" : current.streaming ? "/v2" : "";
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/ws${version}`);
  socket.binaryType = current.streaming ? "arraybuffer" : "blob";
  current.socket = socket;
  socket.onclose = () => { if (session === current) end("Связь с сервером завершилась. Начни разговор снова."); };
  socket.onmessage = async ({ data }) => {
    if (session !== current) return;
    if (current.serverVAD) {
      await handleV3(current, data);
      return;
    }
    if (data instanceof ArrayBuffer) {
      playPCM(current, data);
      return;
    }
    if (data instanceof Blob) {
      current.playback = play(current, new Blob([data], { type: "audio/wav" }));
      return;
    }
    const event = JSON.parse(data);
    switch (event.type) {
      case "ready":
        try {
          await loadLegacyVAD();
          if (!window.vad) throw new Error("VAD unavailable");
          const getStream = async () => {
            const stream = await navigator.mediaDevices.getUserMedia({
              audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
            });
            if (session !== current) {
              stream.getTracks().forEach((track) => track.stop());
              throw new Error("Conversation ended");
            }
            return stream;
          };
          const detector = await window.vad.MicVAD.new({
            model: "v5", baseAssetPath: "/vendor/vad/", onnxWASMBasePath: "/vendor/ort/",
            audioContext: current.context, getStream, resumeStream: getStream,
            redemptionMs: 1800, preSpeechPadMs: 500, minSpeechMs: 250,
            onFrameProcessed: (_probabilities, frame) => captureFrame(current, frame),
            onSpeechRealStart: () => beginCapture(current),
            onVADMisfire: () => {
              if (session === current && current.capturing) finishCapture(current, true);
              else if (session === current && !current.busy) state("listening");
            },
            onSpeechEnd: (samples) => {
              if (current.streaming) {
                finishCapture(current);
                return;
              }
              if (samples.length > 960000) {
                notice("Фраза слишком длинная. Задай более короткий вопрос.");
                state("listening");
                return;
              }
              submit(current, encodeWav(samples));
            },
          });
          if (session !== current) { await detector.destroy(); return; }
          current.vad = detector;
        } catch (error) {
          if (session === current) notice("Микрофон или VAD недоступен. Можно задать вопрос текстом.");
        }
        await startListening(current);
        break;
      case "status":
        if (event.state !== "ready") state(event.state);
        break;
      case "transcript_partial": $("partial").textContent = event.text; break;
      case "answer_partial": $("partial").textContent = "Вики: " + event.text; break;
      case "transcript":
        $("partial").textContent = "";
        addMessage("Ты", event.text);
        break;
      case "audio_start": beginPCM(current, event); break;
      case "audio_end":
        if (current.pcm) {
          current.pcm.ended = true;
          current.pcm.finish();
        }
        break;
      case "answer":
        $("partial").textContent = "";
        addMessage("Вики", event.text, event.sources);
        break;
      case "error": notice(event.message); break;
      case "turn_done":
        $("partial").textContent = "";
        if (current.pcm) {
          current.pcm.ended = true;
          current.pcm.finish();
        }
        await current.playback;
        current.pcm = null;
        await startListening(current);
        break;
    }
  };
}

async function end(message = "") {
  const current = session;
  session = null;
  if (current) {
    current.socket?.close();
    current.stopPlayback?.();
    current.microphone?.getTracks().forEach((track) => track.stop());
    current.capture?.disconnect();
    current.micSource?.disconnect();
    current.micMute?.disconnect();
    try { await current.vad?.destroy(); } catch {}
    try { await current.context?.close(); } catch {}
  }
  if (session) return;
  enableInput(false);
  $("toggle").textContent = "Начать разговор";
  $("skip").hidden = true;
  state("idle");
  $("partial").textContent = "";
  notice(message);
}

$("toggle").addEventListener("click", () => session ? end() : start());
$("skip").addEventListener("click", () => {
  if (session?.serverVAD && session.turnId) sendV3(session, { type: "stop", turn_id: session.turnId });
  session?.stopPlayback?.();
});
$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (session && !session.busy && !session.capturing && question) {
    $("question").value = "";
    submit(session, question);
  }
});
