// PCM streamer: captures a microphone (or any MediaStream audio track),
// resamples to 16 kHz and emits Float32 PCM chunks to a callback. The
// dashboard forwards ONLY the remote caller track to /ws/audio/{sessionId}.
//
// Uses a ScriptProcessorNode (explicitly permitted by the spec) — it runs on
// the main thread but is the most portable option for a dashboard demo and
// needs no separate AudioWorklet module.

const TARGET_SR = 16000;

/**
 * Downsample a Float32 buffer from `srcSR` to 16 kHz via block averaging.
 * Simple and robust for speech; avoids the complexity of a polyphase filter
 * for a real-time dashboard.
 */
function downsample(input, srcSR) {
  if (srcSR === TARGET_SR) return input;
  const ratio = srcSR / TARGET_SR;
  const outLen = Math.floor(input.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(input.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    let n = 0;
    for (let j = start; j < end; j++) {
      sum += input[j];
      n++;
    }
    out[i] = n > 0 ? sum / n : 0;
  }
  return out;
}

export class PcmStreamer {
  constructor({ onPcm, onError, onState } = {}) {
    this.onPcm = onPcm || (() => {});
    this.onError = onError || (() => {});
    this.onState = onState || (() => {});
    this.ctx = null;
    this.stream = null;
    this.source = null;
    this.processor = null;
    this.active = false;
  }

  async start() {
    if (this.active) return;
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
        },
      });
      this.onState("connecting");

      // Prefer a 16 kHz context so no resampling is needed.
      let ctx;
      try {
        ctx = new (window.AudioContext || window.webkitAudioContext)({
          sampleRate: TARGET_SR,
        });
      } catch (_) {
        ctx = new (window.AudioContext || window.webkitAudioContext)();
      }
      this.ctx = ctx;
      if (ctx.state === "suspended") {
        try {
          await ctx.resume();
        } catch (_) {
          /* ignore */
        }
      }

      this.source = ctx.createMediaStreamSource(this.stream);
      const bufferSize = 4096;
      this.processor = ctx.createScriptProcessor(bufferSize, 1, 1);

      this.processor.onaudioprocess = (e) => {
        if (!this.active) return;
        const input = e.inputBuffer.getChannelData(0);
        const pcm = downsample(input, ctx.sampleRate);
        this.onPcm(pcm);
      };

      this.source.connect(this.processor);
      // ScriptProcessor must be connected to destination to fire (even though
      // we don't want to hear it). A zero-gain node keeps it silent.
      const sink = ctx.createGain();
      sink.gain.value = 0;
      this.processor.connect(sink);
      sink.connect(ctx.destination);

      this.active = true;
      this.onState("streaming");
    } catch (err) {
      this.onError(err);
      this.onState("error");
    }
  }

  stop() {
    this.active = false;
    if (this.processor) {
      try {
        this.processor.disconnect();
      } catch (_) {
        /* ignore */
      }
      this.processor.onaudioprocess = null;
      this.processor = null;
    }
    if (this.source) {
      try {
        this.source.disconnect();
      } catch (_) {
        /* ignore */
      }
      this.source = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.ctx) {
      try {
        this.ctx.close();
      } catch (_) {
        /* ignore */
      }
      this.ctx = null;
    }
    this.onState("idle");
  }

  get isActive() {
    return this.active;
  }
}
