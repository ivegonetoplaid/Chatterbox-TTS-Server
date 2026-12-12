"""Soak a running server with many requests and watch its memory, to show growth with use.

It sends `--requests` requests one at a time, with texts of mixed lengths (single words to a few
sentences, some with paralinguistic tags) and the given voices, mostly to /v1/audio/speech and a
share to /tts. Every `--sample-every` requests it reads /api/health, which reports the server
process's RSS and CUDA memory, and writes a row to a TSV. After the run it fits a line to RSS and
to reserved CUDA memory (when the server reports CUDA) against the request count from `--warmup`
on, and fails if either fitted growth exceeds `--max-growth-mib`. Pass many voices to exercise
the voice conditioning cache.

The warm-up is long because a healthy server's memory grows with each new input shape, not with
each request: native per-shape caches (in the process heap and the CUDA allocator) fill as new
text and output lengths arrive, then stop. Replaying the same requests adds nothing. With this mix
on Turbo and 24 voices, RSS rose about 290 MiB over the first 1500 requests, then a fitted 49 MiB
over the next 2000, flat for the last 800; allocated CUDA memory stayed flat throughout.

The TSV also records allocated CUDA memory, to tell a tensor leak (allocated grows) from allocator
caching (only reserved grows). A run with too few samples after the warm-up to fit growth fails.

Uses only the standard library, so it runs from any machine that can reach the server.

  python benchmarks/soak.py [--url URL] [--requests 3000] [--sample-every 50] [--warmup 1500]
                            [--voices Abigail.wav,Connor.wav,Jade.wav] [--tts-share 0.1]
                            [--tts-voice-mode auto] [--seed 1] [--out soak.tsv]
                            [--max-growth-mib 64]

TTS_BASE_URL sets the default URL (http://127.0.0.1:8004). Exit status: 0 pass, 1 growth over
the limit or too few samples to measure it, 2 a request or health check failed.
"""
import argparse
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
import wave

SHORT = ["Hi.", "Okay.", "Yes.", "No.", "Sure.", "Done.", "Got it.", "Thanks!", "One sec.", "Hmm."]
PHRASES = [
    "Your build finished.", "The kettle is ready.", "Two new messages.", "Lights are off now.",
    "It's raining outside.", "Timer's done.", "I'll remind you later.", "The door is locked.",
    "That's a good question.", "Let me check on that.",
]
SENTENCES = [
    "Morning! It's going to rain around noon, so grab a jacket.",
    "The garage door has been open for twenty minutes. Want me to close it?",
    "Okay, I added oat milk and eggs to the grocery list.",
    "Honestly? I think that's a great idea. [chuckle] Let's try it tonight.",
    "Someone is at the front door. It looks like a delivery, and they left a box on the porch.",
    "[sigh] The train is running late again, about fifteen minutes behind schedule.",
    "Two tests failed in the scheduler package, and the rest passed. Want the details?",
    "Ha! [laugh] That's the third time today the cat has knocked something off the shelf.",
]
# Recorded in the TSV. Only RSS and reserved CUDA memory are gated; allocated CUDA memory is there
# to tell a real tensor leak (allocated grows) from allocator caching (only reserved grows).
METRICS = ("rss_mib", "cuda_reserved_mib", "cuda_allocated_mib")
GATED = ("rss_mib", "cuda_reserved_mib")
MIN_FIT_SAMPLES = 3


def make_text(rng):
    r = rng.random()
    if r < 0.3:
        return rng.choice(SHORT)
    if r < 0.8:
        return rng.choice(PHRASES)
    if r < 0.95:
        return rng.choice(SENTENCES)
    return " ".join(rng.sample(SENTENCES, 3))  # a long, chunked input


def fit_slope(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default=os.environ.get("TTS_BASE_URL", "http://127.0.0.1:8004"))
    ap.add_argument("--requests", type=int, default=3000)
    ap.add_argument("--sample-every", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=1500, help="requests before the growth fit")
    ap.add_argument("--voices", default="Abigail.wav,Connor.wav,Jade.wav")
    ap.add_argument("--tts-share", type=float, default=0.1, help="share of requests to /tts")
    ap.add_argument("--tts-voice-mode", choices=("auto", "predefined", "clone"), default="auto",
                    help="voice_mode for /tts; auto asks the server which voices are predefined")
    ap.add_argument("--seed", type=int, default=1, help="seeds the request mix, not synthesis")
    ap.add_argument("--out", default="soak.tsv")
    ap.add_argument("--max-growth-mib", type=float, default=64.0)
    a = ap.parse_args()
    if a.sample_every < 1:
        ap.error("--sample-every must be at least 1")

    base = a.url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    rng = random.Random(a.seed)
    voices = [v.strip() for v in a.voices.split(",")]

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers=headers,
                                     method="POST")
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read()

    def health():
        try:
            with urllib.request.urlopen(base + "/api/health", timeout=10) as r:
                return json.loads(r.read()), ""
        except urllib.error.HTTPError as e:
            return None, e.read().decode(errors="replace")
        except (urllib.error.URLError, OSError) as e:
            return None, str(e)

    predefined = set()
    if a.tts_voice_mode == "auto":
        # /v1/audio/speech finds a voice in either folder, but /tts needs the mode, so ask the
        # server which voices are predefined and send the rest as clone references.
        try:
            with urllib.request.urlopen(base + "/get_predefined_voices", timeout=30) as r:
                predefined = {v["filename"] for v in json.loads(r.read())}
        except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as e:
            print(f"could not list predefined voices: {e}", file=sys.stderr)
            sys.exit(2)

    def voice_mode(voice):
        if a.tts_voice_mode != "auto":
            return a.tts_voice_mode
        return "predefined" if voice in predefined else "clone"

    samples, walls, rtfs, failed = [], [], [], None
    t0 = time.perf_counter()
    with open(a.out, "w") as out:
        out.write("n\tt_s\t" + "\t".join(METRICS) + "\tmean_wall_s\tmean_rtf\n")
        for n in range(1, a.requests + 1):
            text, voice = make_text(rng), rng.choice(voices)
            start = time.perf_counter()
            try:
                if rng.random() < a.tts_share:
                    if voice_mode(voice) == "clone":
                        voice_field = {"voice_mode": "clone", "reference_audio_filename": voice}
                    else:
                        voice_field = {"voice_mode": "predefined", "predefined_voice_id": voice}
                    data = post("/tts", {"text": text, **voice_field, "output_format": "wav",
                                         "split_text": True})
                else:
                    data = post("/v1/audio/speech", {"model": "chatterbox", "input": text,
                                                     "voice": voice, "response_format": "wav"})
                with wave.open(io.BytesIO(data)) as w:
                    audio_s = w.getnframes() / w.getframerate()
            except (urllib.error.URLError, OSError, wave.Error) as e:
                failed = f"request {n} ({voice}, {len(text)} chars) failed: {e}"
                break
            wall = time.perf_counter() - start
            walls.append(wall)
            if audio_s:
                rtfs.append(wall / audio_s)
            if n % a.sample_every == 0 or n == a.requests:
                info, detail = health()
                if info is None:
                    failed = f"health check failed after request {n}: {detail}"
                    break
                mem = [info.get(m) for m in METRICS]
                row = (n, round(time.perf_counter() - t0, 1), *("" if v is None else v for v in mem),
                       round(sum(walls) / len(walls), 3), round(sum(rtfs) / len(rtfs), 3) if rtfs else "")
                out.write("\t".join(map(str, row)) + "\n")
                out.flush()
                print("  ".join(f"{k}={v}" for k, v in zip(("n", "t_s", *METRICS, "mean_wall_s", "mean_rtf"), row)),
                      flush=True)
                samples.append((n, dict(zip(METRICS, mem))))
                walls, rtfs = [], []

    if failed:
        print(failed, file=sys.stderr)
        sys.exit(2)
    lines, ok = check_growth(samples, a.warmup, a.max_growth_mib)
    print("\n".join(lines))
    if not ok:
        sys.exit(1)
    print("PASS")


def check_growth(samples, warmup, max_growth_mib):
    """Gate the fitted growth of each metric the server reports. Returns (report lines, passed).

    `samples` is a list of (request count, {metric: MiB or None}). RSS is always gated. CUDA
    memory is gated only when the server reported it at least once: /api/health leaves the CUDA
    fields out on a server without CUDA.
    """
    reports_cuda = any(m.get("cuda_reserved_mib") is not None for _, m in samples)
    gated = [g for g in GATED if g == "rss_mib" or reports_cuda]
    lines, ok = [], True
    for metric in gated:
        fit = [(n, m[metric]) for n, m in samples if n >= warmup and m.get(metric) is not None]
        if len(fit) < MIN_FIT_SAMPLES:
            # A gate that measured nothing must not pass: too few requests, a warm-up past the
            # end of the run, or health samples that dropped the metric.
            lines.append(f"FAIL: {metric} has {len(fit)} samples after the warm-up; the growth fit "
                         f"needs at least {MIN_FIT_SAMPLES} (raise --requests or lower --warmup/--sample-every)")
            ok = False
            continue
        slope = fit_slope([n for n, _ in fit], [v for _, v in fit])
        growth = slope * (fit[-1][0] - fit[0][0])
        lines.append(f"{metric} from request {fit[0][0]} to {fit[-1][0]}: {fit[0][1]:.0f} -> {fit[-1][1]:.0f} MiB, "
                     f"fitted growth {growth:+.1f} MiB ({slope * 1000:+.1f} per 1000 requests)")
        if growth > max_growth_mib:
            lines.append(f"FAIL: {metric} fitted growth {growth:.1f} MiB is over the {max_growth_mib} MiB limit")
            ok = False
    if not reports_cuda:
        lines.append("cuda_reserved_mib not gated: the server reported no CUDA memory")
    return lines, ok


if __name__ == "__main__":
    main()
