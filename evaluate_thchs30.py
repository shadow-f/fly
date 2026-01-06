"""THCHS-30 批量评估脚本。"""

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from glob import glob
from typing import Iterable, List, Optional, Tuple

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


def recognize_utterance(model: Model, wav_path: str) -> Tuple[str, float, float]:
    """返回识别文本、处理时长、音频时长。"""

    audio = AudioSegment.from_file(wav_path)
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)

    rec = KaldiRecognizer(model, 16000)
    raw = audio.raw_data
    chunk_size = 4000 * 2

    start = time.time()
    for offset in range(0, len(raw), chunk_size):
        rec.AcceptWaveform(raw[offset: offset + chunk_size])
    result = json.loads(rec.FinalResult()).get("text", "")
    end = time.time()

    duration = len(audio) / 1000.0
    return result, end - start, duration


@dataclass
class EvalResult:
    model_path: str
    num_samples: int
    avg_latency: float
    total_latency: float
    real_time_factor: float
    cer: float


def evaluate_model(model_path: str, samples: Iterable[Sample]) -> EvalResult:
    model = Model(model_path)
    total_latency = 0.0
    total_duration = 0.0
    cer_sum = 0.0
    n = 0

    for sample in tqdm(list(samples), desc=f"Evaluating {model_path}"):
        hyp, latency, duration = recognize_utterance(model, sample.wav_path)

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
    main()
