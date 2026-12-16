"""Voice control: microphone -> cut speech by loudness -> local Whisper.
Needs: pip install sounddevice faster-whisper"""
import collections

import numpy as np

RATE, BLOCK = 16000, 480      # 30 ms blocks


def utterances(blocks, start_ratio=3.0, silence=20, min_speech=8):
    """Cuts utterances from a stream of blocks. The threshold follows the noise."""
    noise, speech, quiet = 0.003, [], 0
    lead = collections.deque(maxlen=10)      # keep 300 ms before the speech starts
    loud = 0
    for block in blocks:
        level = float(np.sqrt(np.mean(block ** 2)))
        is_loud = level > max(0.006, noise * start_ratio)
        if not speech:
            if not is_loud:
                noise = 0.95 * noise + 0.05 * level
                lead.append(block)
                continue
            speech, loud, quiet = [*lead], 0, 0
        speech.append(block)
        loud, quiet = loud + is_loud, 0 if is_loud else quiet + 1
        if quiet >= silence:
            if loud >= min_speech:
                yield np.concatenate(speech)
            speech = []
            lead.clear()
    if speech and loud >= min_speech:
        yield np.concatenate(speech)


def listen(on_text, language="fi", model="small"):
    import queue

    import sounddevice
    from faster_whisper import WhisperModel
    whisper = WhisperModel(model, compute_type="int8")
    blocks = queue.Queue()

    def feed(data, *_):
        blocks.put(data[:, 0].copy())

    with sounddevice.InputStream(samplerate=RATE, channels=1, blocksize=BLOCK, dtype="float32", callback=feed):
        for audio in utterances(iter(blocks.get, None)):
            segments, _ = whisper.transcribe(audio, language=language, vad_filter=True)
            text = " ".join(s.text.strip() for s in segments).strip()
            if text:
                on_text(text)
