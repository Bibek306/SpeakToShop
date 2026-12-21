# stt.py
import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel

_model = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=4)

def transcribe_array(sample_rate: int, audio_array: np.ndarray) -> str:
    """Transcribe raw (sample_rate, audio_array) using Groq's whisper-large-v3-turbo API."""
    if audio_array.dtype != np.int16:
        audio_array = np.clip(audio_array, -1.0, 1.0)
        audio_array = (audio_array * 32767).astype(np.int16)

    segment = AudioSegment(
        audio_array.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,
        channels=1 if audio_array.ndim == 1 else audio_array.shape[1],
    )
    buf = io.BytesIO()
    segment.export(buf, format="wav")

    response = _client.audio.transcriptions.create(
        file=("speech.wav", buf.getvalue()),
        model="whisper-large-v3-turbo",
        response_format="text",
        language="en",
    )
    return response.strip() if isinstance(response, str) else response.text.strip()