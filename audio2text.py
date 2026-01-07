import json
import os
import time
import threading
from typing import Callable, Optional

from pydub import AudioSegment
from vosk import KaldiRecognizer, Model


def recognize_speech_from_file(
        model_path: str = r"./vosk-model-cn-0.22",
        audio_path: str = r"./test.wav",
):
    """Load an audio file and run Vosk recognition."""

    if not os.path.exists(model_path):
        raise FileNotFoundError("模型路径不对")
    if not os.path.exists(audio_path):
        raise FileNotFoundError("音频文件不存在")

    audio = AudioSegment.from_file(audio_path)
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)

    model = Model(model_path)
    rec = KaldiRecognizer(model, 16000)

    start_time = time.time()

    raw = audio.raw_data  # PCM16 mono
    chunk_size = 4000 * 2  # 4000 frames * 2 bytes
    for offset in range(0, len(raw), chunk_size):
        rec.AcceptWaveform(raw[offset: offset + chunk_size])

    result = json.loads(rec.FinalResult()).get("text", "")
    end_time = time.time()

    print(result)
    print(f"语音识别耗时: {end_time - start_time:.2f} 秒")
    return result


def recognition(model_path=r"./vosk-model-cn-0.22"):
    import pyaudio
    if not os.path.exists(model_path):
        raise FileNotFoundError("模型路径不对")

    model = Model(model_path)
    recognizer = KaldiRecognizer(model, 16000)

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=4000)
    stream.start_stream()

    print("正在监听麦克风，按 Ctrl+C 退出。")
    try:
        while True:
            data = stream.read(4000, exception_on_overflow=False)
            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                print("识别结果:", result.get("text", ""))
            else:
                partial = json.loads(recognizer.PartialResult())
                # 可选：打印实时中间结果
                print("中间结果:", partial.get("partial", ""))
    except KeyboardInterrupt:
        print("识别结束。")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()


def listen_microphone(
        on_text: Callable[[str], None],
        model_path: str = r"./vosk-model-cn-0.22",
        stop_event: Optional[threading.Event] = None,
        print_partial: bool = False,
):
    """Listen from microphone and call `on_text` on each final recognition.

    This is a small wrapper around Vosk + PyAudio so the caller can integrate
    speech control into other loops (e.g., video processing).
    """
    import pyaudio

    if not os.path.exists(model_path):
        raise FileNotFoundError("模型路径不对")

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
    )
    stream.start_stream()

    print("正在监听麦克风，按 Ctrl+C 或关闭窗口退出。")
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


if __name__ == "__main__":
    # recognition(r'./vosk-model-small-cn-0.22')
    recognition(r'./vosk-model-cn-0.22')
