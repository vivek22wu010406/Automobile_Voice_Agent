"""Independent unit tests for the provider-agnostic AudioPreprocessor (Phase 5A)."""

import audioop
import io
import math
import struct
import wave

import pytest

from backend.services.audio_preprocessor import (
    AudioDurationError,
    AudioPreprocessConfig,
    AudioPreprocessor,
    AudioTooLargeError,
    EmptyAudioError,
    InvalidAudioError,
    SilentAudioError,
    UnsupportedAudioFormatError,
)


def make_sine_wav(
    sample_rate: int = 16000,
    channels: int = 1,
    duration_s: float = 0.5,
    amplitude: int = 12000,
    freq_hz: float = 440.0,
) -> bytes:
    """Generate a synthetic 16-bit PCM WAV byte payload."""
    total_frames = int(sample_rate * duration_s)
    samples: list[int] = []
    for i in range(total_frames):
        val = int(amplitude * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
        for _ in range(channels):
            samples.append(val)

    pcm = struct.pack(f"<{len(samples)}h", *samples)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_out:
        wav_out.setnchannels(channels)
        wav_out.setsampwidth(2)
        wav_out.setframerate(sample_rate)
        wav_out.writeframes(pcm)
    return buf.getvalue()


def test_stereo_44100_wav_converts_to_mono_16000() -> None:
    processor = AudioPreprocessor()
    stereo_44k = make_sine_wav(sample_rate=44100, channels=2, duration_s=0.4, amplitude=12000)

    result = processor.preprocess(stereo_44k, filename="mic_recording.wav")
    assert result.audio_format == "wav"
    assert result.mode == "pcm_wav_processed"
    assert result.sample_rate == 16000
    assert result.channels == 1
    assert result.is_low_volume is False
    assert result.silence_ratio is not None and result.silence_ratio < 0.1
    assert "stereo_to_mono" in result.transforms_applied
    assert "resample_44100_to_16000" in result.transforms_applied

    with wave.open(io.BytesIO(result.audio_bytes), "rb") as wav_in:
        assert wav_in.getnchannels() == 1
        assert wav_in.getframerate() == 16000
        assert wav_in.getsampwidth() == 2


def test_16k_and_8k_mono_wav_passthrough_without_resampling() -> None:
    processor = AudioPreprocessor()

    wav_16k = make_sine_wav(sample_rate=16000, channels=1, duration_s=0.3)
    res_16k = processor.preprocess(wav_16k, filename="clean_16k.wav")
    assert res_16k.sample_rate == 16000
    assert res_16k.transforms_applied == []

    wav_8k = make_sine_wav(sample_rate=8000, channels=1, duration_s=0.3)
    res_8k = processor.preprocess(wav_8k, filename="telephony_8k.wav")
    assert res_8k.sample_rate == 8000
    assert res_8k.transforms_applied == []


def test_empty_oversized_corrupt_unsupported_and_too_long_audio_rejected() -> None:
    processor = AudioPreprocessor(
        config=AudioPreprocessConfig(max_file_size_bytes=200_000, max_duration_seconds=30.0)
    )

    with pytest.raises(EmptyAudioError):
        processor.preprocess(b"", filename="empty.wav")

    with pytest.raises(AudioTooLargeError):
        processor.preprocess(b"\x00" * 200_001, filename="huge.wav")

    with pytest.raises(UnsupportedAudioFormatError):
        processor.preprocess(b"plain text is not audio", filename="notes.txt")

    with pytest.raises(InvalidAudioError):
        processor.preprocess(b"RIFF\x24\x00\x00\x00WAVEfmt ", filename="broken.wav")

    # 31-second 8kHz 1-channel silence-free payload > 30s limit (8000 * 2 * 31 = 496k > 200k, so test with higher size cap)
    long_proc = AudioPreprocessor(config=AudioPreprocessConfig(max_duration_seconds=2.0))
    wav_3s = make_sine_wav(sample_rate=8000, channels=1, duration_s=3.0)
    with pytest.raises(AudioDurationError):
        long_proc.preprocess(wav_3s, filename="too_long.wav")


def test_silence_detection_and_low_volume_flag() -> None:
    processor = AudioPreprocessor()

    silent_wav = make_sine_wav(sample_rate=16000, channels=1, duration_s=0.4, amplitude=0)
    with pytest.raises(SilentAudioError):
        processor.preprocess(silent_wav, filename="silent.wav")

    # Amplitude ~100 on 16-bit scale (-50 dBFS) triggers low volume flag while above -55 dBFS silence floor
    quiet_wav = make_sine_wav(sample_rate=16000, channels=1, duration_s=0.4, amplitude=100)
    quiet_res = processor.preprocess(quiet_wav, filename="quiet.wav")
    assert quiet_res.is_low_volume is True
    assert quiet_res.rms_dbfs is not None and quiet_res.rms_dbfs < -45.0


def test_compressed_formats_validated_passthrough() -> None:
    processor = AudioPreprocessor()

    webm_bytes = b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01" + b"\x00" * 32
    webm_res = processor.preprocess(webm_bytes, filename="recording.webm")
    assert webm_res.audio_format == "webm"
    assert webm_res.mode == "validated_passthrough"
    assert webm_res.content_type == "audio/webm"

    ogg_bytes = b"OggS\x00\x02" + b"\x00" * 32
    ogg_res = processor.preprocess(ogg_bytes, filename="clip.ogg")
    assert ogg_res.audio_format == "ogg"
    assert ogg_res.mode == "validated_passthrough"
    assert ogg_res.content_type == "audio/ogg"


def test_streaming_wav_with_placeholder_header_length_uses_actual_frames() -> None:
    """TTS/streaming WAVs may declare a max data size; duration must come from real bytes."""
    processor = AudioPreprocessor()
    wav = bytearray(make_sine_wav(sample_rate=8000, channels=1, duration_s=1.0))
    # Overwrite RIFF size and data chunk size with 0xFFFFFFFF-style placeholders
    wav[4:8] = (0xFFFFFFFF).to_bytes(4, "little")
    data_idx = wav.find(b"data")
    wav[data_idx + 4 : data_idx + 8] = (0x7FFFFFFF).to_bytes(4, "little")

    res = processor.preprocess(bytes(wav), filename="tts_stream.wav")
    assert res.duration_seconds == pytest.approx(1.0, abs=0.01)
    assert res.sample_rate == 8000


def test_custom_stage_and_streaming_chunk_processing() -> None:
    class GainHalfStage:
        name = "half_gain"

        def process(self, pcm_bytes: bytes, sample_rate: int, channels: int, sample_width: int) -> bytes:
            return audioop.mul(pcm_bytes, sample_width, 0.5)

    processor = AudioPreprocessor(stages=[GainHalfStage()])
    wav_16k = make_sine_wav(sample_rate=16000, channels=1, duration_s=0.2, amplitude=10000)
    res = processor.preprocess(wav_16k, filename="staged.wav")
    assert "stage:half_gain" in res.transforms_applied

    # Streaming chunk: 48kHz stereo 100ms chunk -> 16kHz mono PCM bytes
    chunk_frames = 4800
    stereo_samples = [8000, 8000] * chunk_frames
    pcm_chunk = struct.pack(f"<{len(stereo_samples)}h", *stereo_samples)
    out_chunk = processor.process_chunk(pcm_chunk, sample_rate=48000, channels=2, sample_width=2)
    # 100ms at 16kHz mono 16-bit = 1600 * 2 = 3200 bytes (allowing slight ratecv boundary variance)
    assert 3100 <= len(out_chunk) <= 3300
