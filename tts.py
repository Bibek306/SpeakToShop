# tts.py
import asyncio
import io
import sys
import numpy as np
from pydub import AudioSegment
import edge_tts

VOICE = "en-IN-NeerjaNeural"

# On Windows, ProactorEventLoop often hangs/stalls on aiohttp SSL teardown in edge-tts
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


async def _synthesize_raw(text: str, timeout: float = 12.0) -> bytes:
    communicate = edge_tts.Communicate(text, VOICE)
    mp3_bytes = bytearray()

    async def _collect():
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_bytes.extend(chunk["data"])

    await asyncio.wait_for(_collect(), timeout=timeout)
    return bytes(mp3_bytes)


def synthesize_array(text: str, target_sample_rate: int = 24000):
    if not text or not text.strip():
        text = "I am listening."

    # Use a dedicated loop cleanly without crashing if called from an existing loop
    loop = asyncio.new_event_loop()
    try:
        raw_mp3 = loop.run_until_complete(_synthesize_raw(text))
    finally:
        loop.close()

    segment = (
        AudioSegment.from_file(io.BytesIO(raw_mp3), format="mp3")
        .set_frame_rate(target_sample_rate)
        .set_channels(1)
    )
    samples = np.array(segment.get_array_of_samples(), dtype=np.float32) / 32768.0
    return target_sample_rate, samples.reshape(1, -1)