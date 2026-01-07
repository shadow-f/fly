"""Vosk Speech-To-Text utilities.

This module is intentionally independent from the drone and NLP logic.
It offers:
- Recognize speech from an audio file.
- Listen from microphone and emit finalized utterances via callback.

Notes:
- For audio files, we use pydub (already in requirements) to resample to 16kHz mono PCM16.
  For non-wav formats you may need ffmpeg installed (pydub dependency).
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from pydub import AudioSegment
from vosk import KaldiRecognizer, Model


@dataclass(frozen=True)
class Transcription:
	text: str
	latency_s: float


def _require_exists(path: str, what: str) -> None:
	if not os.path.exists(path):
		raise FileNotFoundError(f"{what}不存在: {path}")


def transcribe_file(
	audio_path: str,
	model_path: str = "./vosk-model-cn-0.22",
) -> Transcription:
	"""Transcribe an audio file and return final text."""

	_require_exists(model_path, "Vosk 模型目录")
	_require_exists(audio_path, "音频文件")

	# Normalize to 16kHz, mono, PCM16
	audio = AudioSegment.from_file(audio_path)
	audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)

	model = Model(model_path)
	rec = KaldiRecognizer(model, 16000)

	raw = audio.raw_data
	if raw is None:
		raise ValueError("音频 raw_data 为空")

	chunk_size = 4000 * 2  # 4000 frames * 2 bytes
	start = time.time()
	for offset in range(0, len(raw), chunk_size):
		rec.AcceptWaveform(raw[offset : offset + chunk_size])
	result = json.loads(rec.FinalResult()).get("text", "")
	end = time.time()

	return Transcription(text=(result or "").strip(), latency_s=end - start)


def listen_microphone(
	on_text: Callable[[str], None],
	model_path: str = "./vosk-model-cn-0.22",
	stop_event: Optional[threading.Event] = None,
	print_partial: bool = False,
	device_index: Optional[int] = None,
) -> None:
	"""Listen from microphone and call `on_text` on each final recognition.

	This runs in the current thread; pass a `stop_event` to request shutdown.
	"""

	# Lazy import so file-mode users don't need PyAudio installed.
	import pyaudio  # type: ignore

	_require_exists(model_path, "Vosk 模型目录")
	if stop_event is None:
		stop_event = threading.Event()

	model = Model(model_path)
	recognizer = KaldiRecognizer(model, 16000)

	p = pyaudio.PyAudio()
	stream = p.open(
		format=pyaudio.paInt16,
		channels=1,
		rate=16000,
		input=True,
		frames_per_buffer=4000,
		input_device_index=device_index,
	)
	stream.start_stream()

	try:
		while not stop_event.is_set():
			data = stream.read(4000, exception_on_overflow=False)
			if recognizer.AcceptWaveform(data):
				result = json.loads(recognizer.Result())
				text = (result.get("text", "") or "").strip()
				if text:
					on_text(text)
			else:
				if print_partial:
					partial = json.loads(recognizer.PartialResult())
					partial_text = (partial.get("partial", "") or "").strip()
					if partial_text:
						print("中间结果:", partial_text)
	finally:
		stream.stop_stream()
		stream.close()
		p.terminate()
