const fs = require('node:fs');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');

const source = fs.readFileSync(path.join(__dirname, '../web/pcm-capture.js'), 'utf8');

for (const sampleRate of [16000, 44100, 48000]) {
  test(`continuous PCM transport at ${sampleRate} Hz`, () => {
    const frames = [];
    let Processor;
    vm.runInNewContext(source, {
      sampleRate,
      AudioWorkletProcessor: class { constructor() { this.port = { postMessage: (data) => frames.push(Buffer.from(data)) }; } },
      registerProcessor: (name, value) => { Processor = value; },
    });
    const capture = new Processor();
    // Two seconds in realistic 128-sample worklet callbacks, including a partial final callback.
    for (let offset = 0; offset < sampleRate * 2; offset += 128) {
      const samples = new Float32Array(Math.min(128, sampleRate * 2 - offset)).fill(0.5);
      capture.process([[samples]]);
    }
    assert.equal(frames.length, Math.floor(32000 / 512));
    for (const frame of frames) {
      assert.equal(frame.length, 1024);
      assert.equal(frame.readInt16LE(0), 16383);
    }
    assert.equal(capture.offset, (32000 % 512) * 2);
  });
}
