// Media adapter only: resample the microphone to 16 kHz and transfer 32 ms PCM16 frames.
class PCMCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.phase = 0;
    this.sum = 0;
    this.offset = 0;
    this.buffer = new ArrayBuffer(1024);
    this.view = new DataView(this.buffer);
  }

  process(inputs) {
    const samples = inputs[0]?.[0];
    if (!samples) return true;
    for (const sample of samples) {
      let remaining = 1;
      while (remaining > 1e-8) {
        const part = Math.min(remaining, this.ratio - this.phase);
        this.sum += sample * part;
        this.phase += part;
        remaining -= part;
        if (this.phase >= this.ratio - 1e-8) {
          const value = Math.max(-1, Math.min(1, this.sum / this.ratio));
          this.view.setInt16(this.offset, value < 0 ? value * 32768 : value * 32767, true);
          this.offset += 2;
          this.phase = 0;
          this.sum = 0;
          if (this.offset === this.buffer.byteLength) {
            this.port.postMessage(this.buffer, [this.buffer]);
            this.buffer = new ArrayBuffer(1024);
            this.view = new DataView(this.buffer);
            this.offset = 0;
          }
        }
      }
    }
    return true;
  }
}

registerProcessor("pcm-capture", PCMCapture);
