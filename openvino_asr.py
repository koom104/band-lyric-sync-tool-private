"""Run Whisper on Intel GPU in a separate Python environment."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import openvino as ov
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from openvino_genai import ASRPipeline


MODELS = {
    name: f"OpenVINO/whisper-{name}-int8-ov"
    for name in ("small", "medium", "large-v3")
}
SAMPLE_RATE = 16000


def recognize(audio_path: Path, model: str, language: str, cache: Path) -> list[list]:
    if "GPU" not in ov.Core().available_devices:
        raise RuntimeError("OpenVINO does not see an Intel GPU.")
    audio = np.frombuffer(subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(audio_path), "-vn",
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
    ]), dtype="<f4")

    # Whisper can assign the leading silence to its first word.
    frame = SAMPLE_RATE // 50
    count = len(audio) // frame
    if not count:
        return []
    rms = np.sqrt(np.mean(audio[:count * frame].reshape(-1, frame) ** 2, axis=1))
    active = rms > max(0.0001, np.percentile(rms, 98) * 0.03)
    runs = np.flatnonzero(np.convolve(active, np.ones(5), mode="valid") >= 3) if count >= 5 else []
    start = max(0, (int(runs[0]) - 6) * frame) if len(runs) else 0
    model_options = {"allow_patterns": ["*.json", "*.xml", "*.bin"]}
    try:
        model_path = snapshot_download(MODELS[model], local_files_only=True, **model_options)
    except LocalEntryNotFoundError:
        model_path = snapshot_download(MODELS[model], **model_options)

    cache.mkdir(parents=True, exist_ok=True)
    pipeline = ASRPipeline(model_path, "GPU", word_timestamps=True, CACHE_DIR=os.fspath(cache))
    settings = {"language": f"<|{language}|>"} if language != "auto" else {}
    result = pipeline.generate(
        audio[start:].tolist(), task="transcribe", return_timestamps=True,
        word_timestamps=True, **settings,
    )
    offset = start / SAMPLE_RATE
    duration = len(audio) / SAMPLE_RATE
    words = []
    for word in (result.words or [[]])[0]:
        first, end = word.start_ts + offset, min(word.end_ts + offset, duration)
        if 0 <= first < end and word.text.strip():
            words.append([first, end, word.text])
    return words


if __name__ == "__main__":
    source, model, language, cache_dir = sys.argv[1:]
    print(json.dumps(recognize(Path(source), model, language, Path(cache_dir))))
