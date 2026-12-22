import io
import os
import wave
import numpy as np
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

_client = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set in environment variables.")
        _client = Groq(api_key=api_key)
    return _client


def _array_to_wav_bytes(audio_array: np.ndarray, sample_rate: int) -> io.BytesIO:
    """Convert a numpy audio array (1D, (1, N), or (N, C)) into a 16-bit mono WAV buffer."""
    audio_array = np.asarray(audio_array)

    if audio_array.ndim > 1:
        # Handle FastRTC shape (1, N) vs standard (N, channels)
        if audio_array.shape[0] <= 2 and audio_array.shape[1] > audio_array.shape[0]:
            audio_array = audio_array.mean(axis=0)
        else:
            audio_array = audio_array.mean(axis=1)

    audio_array = audio_array.flatten()

    # Convert float audio (-1.0 to 1.0) to 16-bit PCM int16 if needed
    if np.issubdtype(audio_array.dtype, np.floating):
        audio_array = np.clip(audio_array, -1.0, 1.0)
        pcm16 = (audio_array * 32767).astype(np.int16)
    else:
        pcm16 = audio_array.astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    buf.name = "audio.wav"
    buf.seek(0)
    return buf


def transcribe_array(audio_array: np.ndarray, sample_rate: int = 16000) -> str:
    """Transcribe a numpy audio array using Groq's Whisper API."""
    if audio_array is None or audio_array.size == 0:
        return ""

    # Skip tiny clips (< 0.1s) so Groq doesn't return 400 audio_too_short
    duration_sec = np.asarray(audio_array).size / float(sample_rate)
    if duration_sec < 0.1:
        return ""

    wav_buffer = _array_to_wav_bytes(audio_array, sample_rate)
    client = _get_client()

    transcription = client.audio.transcriptions.create(
        file=wav_buffer,
        model="whisper-large-v3-turbo",
        language="en",
        response_format="text",
    )
    return transcription.strip() if isinstance(transcription, str) else transcription.text.strip()