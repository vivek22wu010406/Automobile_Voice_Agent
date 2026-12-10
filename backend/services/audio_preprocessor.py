"""Provider-independent audio validation and preprocessing pipeline.

Uses Python standard library modules (`wave`, `audioop`, `io`, `math`) so audio
cleaning, resampling, stereo-to-mono conversion, volume checks, and silence
detection run with minimal latency and zero external native dependencies.
"""

import audioop
import io
import logging
import math
from typing import Literal, Protocol
import wave

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class AudioPreprocessError(Exception):
    """Base exception for audio validation and preprocessing errors."""


class EmptyAudioError(AudioPreprocessError):
    """Raised when uploaded audio contains zero bytes or zero audio frames."""


class AudioTooLargeError(AudioPreprocessError):
    """Raised when audio payload exceeds max_file_size_bytes."""


class UnsupportedAudioFormatError(AudioPreprocessError):
    """Raised when audio format cannot be verified or is not allowed."""


class InvalidAudioError(AudioPreprocessError):
    """Raised when an audio container is malformed or unreadable."""


class AudioDurationError(AudioPreprocessError):
    """Raised when audio duration exceeds max_duration_seconds."""


class SilentAudioError(AudioPreprocessError):
    """Raised when audio contains only silence above the silence threshold."""


class AudioStage(Protocol):
    """Extensible PCM stage hook for future noise reduction, VAD, or echo cancellation."""

    @property
    def name(self) -> str:
        """Human-readable stage identifier."""

    def process(self, pcm_bytes: bytes, sample_rate: int, channels: int, sample_width: int) -> bytes:
        """Transform raw PCM audio bytes and return processed PCM bytes."""


class AudioPreprocessConfig(BaseModel):
    """Provider-agnostic configuration governing audio validation and normalization."""

    target_sample_rate: int = Field(default=16000, ge=8000, le=48000)
    passthrough_sample_rates: tuple[int, ...] = (16000, 8000)
    target_channels: int = Field(default=1, ge=1, le=2)
    target_sample_width_bytes: int = Field(default=2, ge=1, le=4)
    max_duration_seconds: float = Field(default=30.0, gt=0.0)
    max_file_size_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    min_rms_dbfs: float = Field(default=-45.0, le=0.0)
    silence_frame_ms: int = Field(default=20, ge=5, le=200)
    silence_rms_dbfs_threshold: float = Field(default=-55.0, le=0.0)
    silence_ratio_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    reject_silent_audio: bool = True
    allowed_formats: tuple[str, ...] = ("wav", "mp3", "ogg", "webm", "flac", "m4a", "mp4")


class PreprocessedAudio(BaseModel):
    """Normalized audio payload and diagnostic metadata."""

    audio_bytes: bytes
    filename: str
    content_type: str
    audio_format: str
    mode: Literal["pcm_wav_processed", "validated_passthrough"]
    sample_rate: int | None = None
    channels: int | None = None
    duration_seconds: float | None = None
    rms_dbfs: float | None = None
    peak_dbfs: float | None = None
    silence_ratio: float | None = None
    is_low_volume: bool = False
    transforms_applied: list[str] = Field(default_factory=list)


_FORMAT_MIME_TYPES: dict[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "webm": "audio/webm",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "mp4": "audio/mp4",
}

_FORMAT_EXTENSIONS: dict[str, str] = {
    "wav": ".wav",
    "mp3": ".mp3",
    "ogg": ".ogg",
    "webm": ".webm",
    "flac": ".flac",
    "m4a": ".m4a",
    "mp4": ".mp4",
}


class AudioPreprocessor:
    """Validates and normalizes audio bytes before passing to an STT provider."""

    def __init__(
        self,
        config: AudioPreprocessConfig | None = None,
        stages: list[AudioStage] | None = None,
    ) -> None:
        self._config = config or AudioPreprocessConfig()
        self._stages = list(stages or [])

    @property
    def config(self) -> AudioPreprocessConfig:
        """Return active preprocessing configuration."""
        return self._config

    def preprocess(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        content_type: str | None = None,
    ) -> PreprocessedAudio:
        """Validate format/size and normalize PCM WAV audio for downstream STT."""
        if not audio_bytes:
            raise EmptyAudioError("Audio payload is empty.")

        if len(audio_bytes) > self._config.max_file_size_bytes:
            raise AudioTooLargeError(
                f"Audio size ({len(audio_bytes)} bytes) exceeds limit of {self._config.max_file_size_bytes} bytes."
            )

        detected_format = self._detect_format(audio_bytes, filename=filename)
        if detected_format is None or detected_format not in self._config.allowed_formats:
            raise UnsupportedAudioFormatError(
                "Unsupported or unrecognized audio format. Please upload WAV, WebM, OGG, MP3, FLAC, or M4A."
            )

        if detected_format == "wav":
            return self._process_wav(audio_bytes, filename=filename)

        canonical_mime = _FORMAT_MIME_TYPES.get(detected_format, content_type or "application/octet-stream")
        safe_name = self._ensure_extension(filename, detected_format)
        logger.info(
            "[AUDIO_PREPROCESS] format=%s mode=validated_passthrough bytes=%d",
            detected_format,
            len(audio_bytes),
        )
        return PreprocessedAudio(
            audio_bytes=audio_bytes,
            filename=safe_name,
            content_type=canonical_mime,
            audio_format=detected_format,
            mode="validated_passthrough",
            transforms_applied=["format_validated_passthrough"],
        )

    def process_chunk(
        self,
        pcm_chunk: bytes,
        sample_rate: int,
        channels: int = 1,
        sample_width: int = 2,
    ) -> bytes:
        """Lightweight streaming-ready PCM chunk normalizer (width, mono, resample, stages)."""
        if not pcm_chunk:
            raise EmptyAudioError("PCM audio chunk is empty.")
        if sample_rate <= 0:
            raise InvalidAudioError(f"Invalid sample_rate: {sample_rate}")
        if channels not in (1, 2):
            raise InvalidAudioError(f"Unsupported channel count for chunk processing: {channels}")
        if sample_width not in (1, 2, 3, 4):
            raise InvalidAudioError(f"Unsupported PCM sample width: {sample_width} bytes")

        pcm, cur_rate, cur_channels, cur_width, _ = self._normalize_pcm(
            pcm_bytes=pcm_chunk,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
        )
        for stage in self._stages:
            pcm = stage.process(pcm, cur_rate, cur_channels, cur_width)
        return pcm

    def _process_wav(self, audio_bytes: bytes, filename: str) -> PreprocessedAudio:
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wav_in:
                channels = wav_in.getnchannels()
                sample_width = wav_in.getsampwidth()
                sample_rate = wav_in.getframerate()
                n_frames = wav_in.getnframes()
                comp_type = wav_in.getcomptype()
                if comp_type != "NONE":
                    raise InvalidAudioError(f"Unsupported compressed WAV codec '{comp_type}'; expected PCM.")
                pcm_bytes = wav_in.readframes(n_frames)
        except InvalidAudioError:
            raise
        except (wave.Error, EOFError) as exc:
            raise InvalidAudioError(f"Malformed WAV audio data: {exc}") from exc

        if n_frames == 0 or not pcm_bytes:
            raise EmptyAudioError("WAV audio contains zero frames.")
        if sample_rate <= 0:
            raise InvalidAudioError(f"Invalid WAV sample rate: {sample_rate}")
        if channels not in (1, 2):
            raise InvalidAudioError(f"Unsupported WAV channel count: {channels} (expected 1 or 2).")
        if sample_width not in (1, 2, 3, 4):
            raise InvalidAudioError(f"Unsupported WAV sample width: {sample_width} bytes.")

        # Streaming WAV writers (e.g. TTS engines) often put a placeholder data length in the
        # header. Derive the real frame count from the PCM bytes actually present.
        frame_size = channels * sample_width
        actual_frames = len(pcm_bytes) // frame_size
        if actual_frames == 0:
            raise EmptyAudioError("WAV audio contains zero frames.")
        pcm_bytes = pcm_bytes[: actual_frames * frame_size]
        n_frames = actual_frames

        duration_seconds = n_frames / float(sample_rate)
        if duration_seconds > self._config.max_duration_seconds:
            raise AudioDurationError(
                f"Audio duration ({duration_seconds:.2f}s) exceeds maximum of {self._config.max_duration_seconds:.1f}s."
            )

        pcm, out_rate, out_channels, out_width, transforms = self._normalize_pcm(
            pcm_bytes=pcm_bytes,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
        )

        for stage in self._stages:
            pcm = stage.process(pcm, out_rate, out_channels, out_width)
            transforms.append(f"stage:{stage.name}")

        rms = audioop.rms(pcm, out_width)
        peak = audioop.max(pcm, out_width)
        max_possible = float((1 << (out_width * 8 - 1)) - 1)

        rms_dbfs = self._to_dbfs(rms, max_possible)
        peak_dbfs = self._to_dbfs(peak, max_possible)
        is_low_volume = rms_dbfs < self._config.min_rms_dbfs
        silence_ratio = self._compute_silence_ratio(
            pcm_bytes=pcm,
            sample_rate=out_rate,
            channels=out_channels,
            sample_width=out_width,
            max_possible=max_possible,
        )

        if self._config.reject_silent_audio and (
            rms == 0 or silence_ratio >= self._config.silence_ratio_threshold
        ):
            raise SilentAudioError(
                "Audio appears to be silent or contains no detectable speech energy."
            )

        out_buf = io.BytesIO()
        with wave.open(out_buf, "wb") as wav_out:
            wav_out.setnchannels(out_channels)
            wav_out.setsampwidth(out_width)
            wav_out.setframerate(out_rate)
            wav_out.writeframes(pcm)

        out_bytes = out_buf.getvalue()
        safe_name = self._ensure_extension(filename, "wav")

        logger.info(
            "[AUDIO_PREPROCESS] format=wav mode=pcm_wav_processed rate=%d ch=%d dur=%.2fs "
            "rms_dbfs=%.1f silence_ratio=%.2f low_vol=%s transforms=%s",
            out_rate,
            out_channels,
            duration_seconds,
            rms_dbfs,
            silence_ratio,
            is_low_volume,
            transforms,
        )

        return PreprocessedAudio(
            audio_bytes=out_bytes,
            filename=safe_name,
            content_type="audio/wav",
            audio_format="wav",
            mode="pcm_wav_processed",
            sample_rate=out_rate,
            channels=out_channels,
            duration_seconds=round(duration_seconds, 3),
            rms_dbfs=round(rms_dbfs, 2),
            peak_dbfs=round(peak_dbfs, 2),
            silence_ratio=round(silence_ratio, 3),
            is_low_volume=is_low_volume,
            transforms_applied=transforms,
        )

    def _normalize_pcm(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
        channels: int,
        sample_width: int,
    ) -> tuple[bytes, int, int, int, list[str]]:
        """Normalize bit depth, channel count, and sample rate for PCM frames."""
        pcm = pcm_bytes
        cur_width = sample_width
        cur_channels = channels
        cur_rate = sample_rate
        transforms: list[str] = []

        if cur_width != self._config.target_sample_width_bytes:
            if cur_width == 1:
                # 8-bit WAV PCM is unsigned; bias to signed before scaling to 16-bit
                pcm = audioop.bias(pcm, 1, -128)
            pcm = audioop.lin2lin(pcm, cur_width, self._config.target_sample_width_bytes)
            cur_width = self._config.target_sample_width_bytes
            transforms.append(f"bit_depth_{cur_width * 8}bit")

        if cur_channels == 2 and self._config.target_channels == 1:
            pcm = audioop.tomono(pcm, cur_width, 0.5, 0.5)
            cur_channels = 1
            transforms.append("stereo_to_mono")

        if cur_rate not in self._config.passthrough_sample_rates:
            target_rate = self._config.target_sample_rate
            pcm, _ = audioop.ratecv(pcm, cur_width, cur_channels, cur_rate, target_rate, None)
            transforms.append(f"resample_{cur_rate}_to_{target_rate}")
            cur_rate = target_rate

        return pcm, cur_rate, cur_channels, cur_width, transforms

    def _compute_silence_ratio(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
        channels: int,
        sample_width: int,
        max_possible: float,
    ) -> float:
        """Compute fraction of fixed-size frames below silence_rms_dbfs_threshold."""
        frame_samples = max(1, int(sample_rate * self._config.silence_frame_ms / 1000))
        frame_bytes = frame_samples * channels * sample_width
        total_frames = 0
        silent_frames = 0

        for offset in range(0, len(pcm_bytes), frame_bytes):
            chunk = pcm_bytes[offset : offset + frame_bytes]
            if len(chunk) < channels * sample_width:
                continue
            total_frames += 1
            frame_rms = audioop.rms(chunk, sample_width)
            frame_dbfs = self._to_dbfs(frame_rms, max_possible)
            if frame_dbfs < self._config.silence_rms_dbfs_threshold:
                silent_frames += 1

        if total_frames == 0:
            return 1.0
        return silent_frames / float(total_frames)

    @staticmethod
    def _to_dbfs(amplitude: int, max_possible: float) -> float:
        if amplitude <= 0 or max_possible <= 0:
            return -120.0
        return max(-120.0, 20.0 * math.log10(amplitude / max_possible))

    @staticmethod
    def _detect_format(audio_bytes: bytes, filename: str) -> str | None:
        """Identify container format using magic bytes (with m4a/mp4 hint from filename)."""
        header = audio_bytes[:16]
        if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
            return "wav"
        if header.startswith(b"\x1a\x45\xdf\xa3"):
            return "webm"
        if header.startswith(b"OggS"):
            return "ogg"
        if header.startswith(b"fLaC"):
            return "flac"
        if header.startswith(b"ID3") or (
            len(header) >= 2 and header[0] == 0xFF and header[1] in (0xFB, 0xF3, 0xF2, 0xE3)
        ):
            return "mp3"
        if len(header) >= 8 and header[4:8] == b"ftyp":
            return "m4a" if filename.lower().endswith(".m4a") else "mp4"
        return None

    @staticmethod
    def _ensure_extension(filename: str, audio_format: str) -> str:
        ext = _FORMAT_EXTENSIONS.get(audio_format, "")
        clean = (filename or f"audio{ext}").strip() or f"audio{ext}"
        if ext and not clean.lower().endswith(ext):
            base = clean.rsplit(".", 1)[0] if "." in clean else clean
            return f"{base}{ext}"
        return clean
