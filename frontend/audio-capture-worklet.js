/**
 * Dedicated Web Audio rendering-thread processor for continuous 16 kHz mono PCM capture
 * and low-latency frame energy / zero-crossing analysis for browser VAD & barge-in.
 */
class DealershipAudioCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.frameSamples = 320; // 20 ms @ 16 kHz = 320 samples (640 bytes Int16)
    this.ratio = sampleRate / this.targetRate;
    this.srcCarry = 0;
    this.accumSum = 0;
    this.accumCount = 0;

    this.pcmFrame = new Int16Array(this.frameSamples);
    this.frameWriteIdx = 0;
    this.energySqSum = 0;
    this.zeroCrossings = 0;
    this.prevSampleSign = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) {
      return true;
    }

    const channel = input[0];
    const ratio = this.ratio;

    for (let i = 0; i < channel.length; i++) {
      this.accumSum += channel[i];
      this.accumCount += 1;
      this.srcCarry += 1;

      if (this.srcCarry >= ratio) {
        this.srcCarry -= ratio;
        const avg = this.accumCount > 0 ? this.accumSum / this.accumCount : channel[i];
        this.accumSum = 0;
        this.accumCount = 0;

        const clamped = avg < -1 ? -1 : avg > 1 ? 1 : avg;
        const int16 = clamped < 0 ? (clamped * 0x8000) | 0 : (clamped * 0x7fff) | 0;

        this.pcmFrame[this.frameWriteIdx++] = int16;
        this.energySqSum += clamped * clamped;

        const sign = clamped >= 0.002 ? 1 : clamped <= -0.002 ? -1 : 0;
        if (sign !== 0 && this.prevSampleSign !== 0 && sign !== this.prevSampleSign) {
          this.zeroCrossings += 1;
        }
        if (sign !== 0) {
          this.prevSampleSign = sign;
        }

        if (this.frameWriteIdx >= this.frameSamples) {
          const rms = Math.sqrt(this.energySqSum / this.frameSamples);
          const rmsDb = 20 * Math.log10(Math.max(rms, 1e-6));
          const zcr = this.zeroCrossings / this.frameSamples;

          const out = this.pcmFrame;
          this.port.postMessage(
            {
              pcmBuffer: out.buffer,
              rmsDb,
              zcr,
            },
            [out.buffer]
          );

          this.pcmFrame = new Int16Array(this.frameSamples);
          this.frameWriteIdx = 0;
          this.energySqSum = 0;
          this.zeroCrossings = 0;
        }
      }
    }

    return true;
  }
}

registerProcessor("dealership-audio-capture", DealershipAudioCaptureProcessor);
