"""Benchmark FP32 CPU transcription (one model per process for peak RSS).

From the checkout root: PYTHONPATH=. python benchmarks/cpu_benchmark.py --model tiny
Repeat with --model base. Use the same PyTorch build and thread count across revisions.
Peak RSS requires Unix; it is reported as null when unavailable.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import whisper
from whisper.audio import SAMPLE_RATE
from whisper.decoding import DecodingTask

try:
    import resource
except ImportError:
    resource = None


def peak_rss_mib():
    if resource is None:
        return None
    units_per_mib = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units_per_mib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("tiny", "base"), required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--language", default=None)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.runs) < 1 or args.warmup < 0:
        parser.error("threads and runs must be positive; warmup must be nonnegative")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    audio_path = Path(__file__).resolve().parents[1] / "tests" / "jfk.flac"
    audio = np.tile(whisper.load_audio(str(audio_path)), 3)
    model = whisper.load_model(args.model, device="cpu")
    original_loop = DecodingTask._main_loop
    generated_tokens = 0
    decoding_seconds = 0.0

    def timed_loop(task, features, tokens):
        nonlocal generated_tokens, decoding_seconds
        start = perf_counter()
        result = original_loop(task, features, tokens)
        decoding_seconds += perf_counter() - start
        generated_tokens += result[0].shape[-1] - tokens.shape[-1]
        return result

    def transcribe():
        return model.transcribe(
            audio, language=args.language, fp16=False, temperature=0, verbose=None
        )

    for _ in range(args.warmup):
        transcribe()

    latencies, decoding_rates, token_counts = [], [], []
    text_hashes = set()
    for _ in range(args.runs):
        with patch.object(DecodingTask, "_main_loop", timed_loop):
            generated_tokens, decoding_seconds = 0, 0.0
            start = perf_counter()
            result = transcribe()
            latencies.append(perf_counter() - start)
        decoding_rates.append(generated_tokens / decoding_seconds)
        token_counts.append(generated_tokens)
        text_hashes.add(hashlib.sha256(result["text"].encode("utf-8")).hexdigest())
    if len(text_hashes) != 1 or len(set(token_counts)) != 1:
        raise RuntimeError("greedy transcription was not consistent across runs")

    print(
        json.dumps(
            {
                "model": args.model,
                "torch": torch.__version__,
                "threads": args.threads,
                "audio_seconds": audio.size / SAMPLE_RATE,
                "language": args.language,
                "warmup_runs": args.warmup,
                "transcribe_seconds": latencies,
                "median_transcribe_seconds": median(latencies),
                "median_decoding_tokens_per_second": median(decoding_rates),
                "generated_tokens": token_counts[0],
                "peak_rss_mib": peak_rss_mib(),
                "text_sha256": text_hashes.pop(),
            },
            indent=2,
        ),
        flush=True,
    )

    if args.profile:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profiler:
            transcribe()
        print(
            profiler.key_averages().table(sort_by="self_cpu_time_total", row_limit=20)
        )


if __name__ == "__main__":
    main()
