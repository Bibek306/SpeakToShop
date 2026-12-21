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
    """Convert a numpy audio array into an in-memory WAV file buffer."""
    # Ensure 1D mono array
    if audio_array.ndim > 1:
        audio_array = audio_array.mean(axis=1)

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
    if audio_array is None or len(audio_array) == 0:
        return ""

    wav_buffer = _array_to_wav_bytes(audio_array, sample_rate)
    client = _get_client()

    transcription = client.audio.transcriptions.create(
        file=wav_buffer,
        model="whisper-large-v3-turbo",
        response_format="text",
    )
    return transcription.strip() if isinstance(transcription, str) else transcription.text.strip()