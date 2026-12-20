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
    if (session === current) current.socket.send(data);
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

async function start() {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/ws`);
  socket.binaryType = "blob";
  const current = { socket, vad: null, busy: true, playback: Promise.resolve(), audio: $("audio") };
  session = current;
  try {
    current.context = new AudioContext();
    current.context.resume().catch(() => {});
  } catch {}
  $("toggle").textContent = "Завершить разговор";
  $("messages").replaceChildren();
  notice();
  state("connecting");
  socket.onclose = () => { if (session === current) end("Связь с сервером завершилась. Начни разговор снова."); };
  socket.onmessage = async ({ data }) => {
    if (session !== current) return;
    if (data instanceof Blob) {
      current.playback = play(current, new Blob([data], { type: "audio/wav" }));
      return;
    }
    const event = JSON.parse(data);
    switch (event.type) {
      case "ready":
        try {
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
            onSpeechRealStart: () => { if (session === current && !current.busy) state("voice"); },
            onVADMisfire: () => { if (session === current && !current.busy) state("listening"); },
            onSpeechEnd: (samples) => {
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
      case "transcript": addMessage("Ты", event.text); break;
      case "answer": addMessage("Вики", event.text, event.sources); break;
      case "error": notice(event.message); break;
      case "turn_done":
        await current.playback;
        await startListening(current);
        break;
    }
  };
}

async function end(message = "") {
  const current = session;
  session = null;
  if (current) {
    current.socket.close();
    current.stopPlayback?.();
    try { await current.vad?.destroy(); } catch {}
    try { await current.context?.close(); } catch {}
  }
  if (session) return;
  enableInput(false);
  $("toggle").textContent = "Начать разговор";
  $("skip").hidden = true;
  state("idle");
  notice(message);
}

$("toggle").addEventListener("click", () => session ? end() : start());
$("skip").addEventListener("click", () => session?.stopPlayback?.());
$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (session && !session.busy && question) {
    $("question").value = "";
    submit(session, question);
  }
});
