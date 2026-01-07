"""THCHS-30 批量评估脚本。"""

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from glob import glob
from typing import Callable, Iterable, List, Optional, Tuple

import numpy as np
from pydub import AudioSegment
from tqdm import tqdm
from vosk import KaldiRecognizer, Model


def _keep_chinese(text: str) -> str:
    filtered = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text)
    return "".join(filtered)


def _choose_trn_line(lines: List[str]) -> str:
    for line in lines:
        if re.search(r"[\u4e00-\u9fff]", line):
            return line
    return lines[-1] if lines else ""


def _find_split_wavs(data_root: str, split: str) -> List[str]:

    patterns = [
        os.path.join(data_root, split, "*.wav"),
        os.path.join(data_root, "data", split, "*.wav"),
    ]
    wavs: List[str] = []
    for pat in patterns:
        wavs.extend(glob(pat))
    return sorted(wavs)


@dataclass
class Sample:
    wav_path: str
    transcript: str


def load_split(data_root: str, split: str) -> List[Sample]:
    wavs = _find_split_wavs(data_root, split)
    samples: List[Sample] = []
    for wav in wavs:
        trn_candidates = [wav + ".trn", os.path.splitext(wav)[0] + ".trn"]
        trn_path: Optional[str] = next((c for c in trn_candidates if os.path.exists(c)), None)
        with open(trn_path or trn_candidates[0], "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        raw_txt = _choose_trn_line(lines)
        samples.append(Sample(wav, _keep_chinese(raw_txt)))

    return samples


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + cost,
                )
            )
        previous = current
    return previous[-1]


def cer(ref: str, hyp: str) -> float:
    ref = ref.strip()
    hyp = hyp.strip()
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def recognize_utterance(
    model: Model,
    wav_path: str,
    transform: Optional[Callable[[AudioSegment], AudioSegment]] = None,
) -> Tuple[str, float, float]:
    """返回识别文本、处理时长、音频时长。"""

    audio = AudioSegment.from_file(wav_path)
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)

    if transform is not None:
        audio = transform(audio)
        if not isinstance(audio, AudioSegment):
            raise TypeError("transform must return an AudioSegment instance")
        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)

    rec = KaldiRecognizer(model, 16000)
    raw = audio.raw_data
    if raw is None:
        raise ValueError("AudioSegment.raw_data unexpectedly returned None")
    chunk_size = 4000 * 2

    start = time.time()
    for offset in range(0, len(raw), chunk_size):
        rec.AcceptWaveform(raw[offset: offset + chunk_size])
    result = json.loads(rec.FinalResult()).get("text", "")
    end = time.time()

    duration = len(audio) / 1000.0
    return result, end - start, duration


def _add_white_noise(
    audio: AudioSegment, snr_db: float, rng: Optional[np.random.Generator] = None
) -> AudioSegment:
    """按照给定的信噪比向音频中加入白噪声。"""

    if rng is None:
        rng = np.random.default_rng()

    samples = np.array(audio.get_array_of_samples()).astype(np.float32)
    if samples.size == 0:
        return audio

    signal_rms = np.sqrt(np.mean(samples ** 2))
    if signal_rms == 0:
        return audio

    noise_rms = signal_rms / (10 ** (snr_db / 20))
    noise = rng.normal(0.0, noise_rms, samples.shape)
    noisy_samples = samples + noise

    dtype_map = {1: np.int8, 2: np.int16, 4: np.int32}
    dtype = dtype_map.get(audio.sample_width)
    if dtype is None:
        raise ValueError(f"Unsupported sample width: {audio.sample_width}")

    info = np.iinfo(dtype)
    noisy_samples = np.clip(noisy_samples, info.min, info.max).astype(dtype)
    return audio._spawn(noisy_samples.tobytes())


@dataclass
class EvalResult:
    model_path: str
    num_samples: int
    avg_latency: float
    total_latency: float
    real_time_factor: float
    cer: float


def evaluate_model(
    model_path: str,
    samples: Iterable[Sample],
    transform: Optional[Callable[[AudioSegment], AudioSegment]] = None,
) -> EvalResult:
    model = Model(model_path)
    total_latency = 0.0
    total_duration = 0.0
    cer_sum = 0.0
    n = 0

    for sample in tqdm(list(samples), desc=f"Evaluating {model_path}"):
        hyp, latency, duration = recognize_utterance(
            model, sample.wav_path, transform=transform
        )

        hyp_norm = _keep_chinese(hyp)
        ref_norm = sample.transcript

        total_latency += latency
        total_duration += duration
        cer_sum += cer(ref_norm, hyp_norm)
        n += 1

    avg_latency = total_latency / n if n else 0.0
    rtf = total_latency / total_duration if total_duration > 0 else 0.0
    return EvalResult(
        model_path=model_path,
        num_samples=n,
        avg_latency=avg_latency,
        total_latency=total_latency,
        real_time_factor=rtf,
        cer=cer_sum / n if n else 0.0,
    )


def evaluate_two_models_with_noise(
    model_a_path: str,
    model_b_path: str,
    data_root: str,
    split: str = "test",
    num_samples: int = 100,
    snr_db: float = 20.0,
    seed: Optional[int] = None,
) -> Tuple[EvalResult, EvalResult]:
    """在加入指定信噪比白噪声的情况下评估两个模型的 CER。"""

    samples = load_split(data_root, split)
    if not samples:
        raise ValueError(f"No samples found under {data_root} for split '{split}'")

    selected = samples[:num_samples]
    if len(selected) < num_samples:
        tqdm.write(
            f"Warning: requested {num_samples} samples but only {len(selected)} are available."
        )

    rng = np.random.default_rng(seed)

    def transform(audio: AudioSegment) -> AudioSegment:
        return _add_white_noise(audio, snr_db, rng)

    res_a = evaluate_model(model_a_path, selected, transform=transform)
    res_b = evaluate_model(model_b_path, selected, transform=transform)

    return res_a, res_b


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估 THCHS-30 上的 Vosk 模型")
    parser.add_argument("--data-root", default="./data_thchs30", help="THCHS-30 解压后的根目录")
    parser.add_argument("--models", nargs="+", required=True, help="待评估的模型目录（可多个）")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"], help="选择数据划分")
    return parser.parse_args()


def main():
    args = parse_args()
    samples = load_split(args.data_root, args.split)

    results: List[EvalResult] = []
    for model_path in args.models:
        res = evaluate_model(model_path, samples)
        results.append(res)
    header = (
        "模型",
        "样本数",
        "总耗时(s)",
        "平均耗时(s)",
        "RTF",
        "CER",
    )
    print("\n" + " | ".join(header))
    print("-" * 80)
    for r in results:
        print(
            " | ".join(
                [
                    os.path.basename(r.model_path),
                    f"{r.num_samples}",
                    f"{r.total_latency:.2f}",
                    f"{r.avg_latency:.3f}",
                    f"{r.real_time_factor:.3f}",
                    f"{r.cer:.3f}",
                ]
            )
        )


if __name__ == "__main__":
    # main()
    res_a, res_b = evaluate_two_models_with_noise(
        model_a_path="vosk-model-small-cn-0.22",
        model_b_path="vosk-model-cn-0.22",
        data_root="./data_thchs30",
        split="test",       # 可选：train/dev/test
        num_samples=20,     # 可选调整
        snr_db=60,          # 可选信噪比
        seed=42             # 可选：设定后噪声可复现
    )
    print(res_a.cer, res_b.cer)