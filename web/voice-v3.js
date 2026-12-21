/* Continuous media transport. Speech boundaries and interruption policy are server events. */
async function startServerCapture(current) {
  try {
    const microphone = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    if (session !== current) {
      microphone.getTracks().forEach((track) => track.stop());
      return;
    }
    current.microphone = microphone;
    await current.context.audioWorklet.addModule("/pcm-capture.js");
    if (session !== current) return;
    const source = current.context.createMediaStreamSource(microphone);
    const capture = new AudioWorkletNode(current.context, "pcm-capture");
    const mute = current.context.createGain();
    mute.gain.value = 0;
    capture.port.onmessage = ({ data }) => {
      if (session !== current || current.socket.readyState !== WebSocket.OPEN) return;
      if (current.socket.bufferedAmount > 64000) {
        end("Соединение слишком медленное для голосового потока. Начни разговор снова.");
        return;
      }
      current.socket.send(data);
    };
    source.connect(capture).connect(mute).connect(current.context.destination);
    current.capture = capture;
    current.micSource = source;
    current.micMute = mute;
  } catch (error) {
    current.microphone?.getTracks().forEach((track) => track.stop());
    current.microphone = null;
    if (session === current) notice("Микрофон недоступен. Можно задать вопрос текстом.");
  }
}

function sendV3(current, event) {
  if (session === current && current.socket.readyState === WebSocket.OPEN) {
    current.socket.send(JSON.stringify(event));
  }
}

function readyV3(current) {
  if (session !== current) return;
  current.busy = false;
  current.capturing = false;
  $("partial").textContent = "";
  enableInput(true);
  state(current.microphone ? "listening" : "text");
}

function acknowledgeSegment(current, playback, segment) {
  if (session !== current || current.turnId !== playback.turnId || playback.skipped) return;
  if (segment.ended && segment.pending === 0 && !segment.acknowledged) {
    segment.acknowledged = true;
    sendV3(current, { type: "segment_played", turn_id: playback.turnId, index: segment.index });
  }
}

function completeV3(current) {
  if (session !== current || !current.turnId || !current.turnDone) return;
  if (current.pcm && (!current.pcm.finished || current.pcm.skipped)) return;
  sendV3(current, { type: "playback_done", turn_id: current.turnId });
  current.turnId = 0;
  current.pcm = null;
  readyV3(current);
}

async function handleV3(current, data) {
  if (session !== current) return;
  if (data instanceof ArrayBuffer) {
    if (data.byteLength < 6 || new DataView(data).getUint32(0) !== current.turnId) return;
    playPCM(current, data.slice(4));
    return;
  }
  const event = JSON.parse(data);
  if (event.type === "ready") {
    await startServerCapture(current);
    if (!current.turnId) readyV3(current);
    return;
  }
  if (event.type === "error" && event.turn_id === 0) {
    notice(event.message);
    return;
  }
  if (event.type === "turn_started") {
    current.turnId = event.turn_id;
    current.turnDone = false;
    current.answerElement = null;
    current.busy = true;
    current.capturing = event.mode === "voice";
    enableInput(false);
    notice();
    state(current.capturing ? "voice" : "planning");
    return;
  }
  if (event.turn_id !== current.turnId) return;
  switch (event.type) {
    case "speech_ended":
      current.capturing = false;
      state("transcribing");
      break;
    case "status":
      if (event.state !== "ready") state(event.state);
      break;
    case "transcript_partial": $("partial").textContent = event.text; break;
    case "transcript":
      $("partial").textContent = "";
      addMessage("Ты", event.text);
      break;
    case "answer_partial": $("partial").textContent = "Вики: " + event.text; break;
    case "answer":
      $("partial").textContent = "";
      current.answerElement = addMessage("Вики", event.text, event.sources);
      break;
    case "audio_start": beginPCM(current, event); break;
    case "segment_start":
      if (current.pcm) {
        const segment = { index: event.index, pending: 0, ended: false, acknowledged: false };
        current.pcm.segments.set(event.index, segment);
        current.pcm.segment = segment;
      }
      break;
    case "segment_end": {
      const segment = current.pcm?.segments.get(event.index);
      if (segment) {
        segment.ended = true;
        acknowledgeSegment(current, current.pcm, segment);
      }
      break;
    }
    case "audio_end":
      if (current.pcm) {
        current.pcm.ended = true;
        current.pcm.finish();
      }
      break;
    case "turn_done":
      current.turnDone = true;
      completeV3(current);
      break;
    case "turn_cancelled": {
      current.turnId = 0;
      current.stopPlayback?.();
      current.pcm = null;
      if (current.answerElement) {
        current.answerElement.querySelector("small").textContent = "Вики · прервано";
        current.answerElement.querySelector("p").textContent = event.heard_text || "Ответ прерван.";
        current.answerElement.querySelector(".sources")?.remove();
      } else if (event.heard_text) {
        addMessage("Вики · прервано", event.heard_text);
      }
      readyV3(current);
      break;
    }
    case "error": notice(event.message); break;
  }
}
