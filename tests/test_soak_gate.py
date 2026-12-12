"""The soak gate must pass a healthy CPU-only server and still fail when nothing was measured.

/api/health leaves the CUDA fields out on a server without CUDA, so the soak test gates RSS
always and CUDA memory only when the server reported it. Pure Python, no server needed.

Run: python -m pytest tests/test_soak_gate.py   (or python tests/test_soak_gate.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from soak import check_growth  # noqa: E402

FLAT_RSS = [(n, {"rss_mib": 2000.0, "cuda_reserved_mib": None, "cuda_allocated_mib": None})
            for n in range(50, 301, 50)]


def cuda(n, rss=2000.0, reserved=5000.0):
    return (n, {"rss_mib": rss, "cuda_reserved_mib": reserved, "cuda_allocated_mib": 4000.0})


def test_cpu_server_passes_on_rss_alone():
    lines, ok = check_growth(FLAT_RSS, warmup=100, max_growth_mib=64)
    assert ok, lines
    assert any("not gated" in line for line in lines)


def test_cpu_server_with_too_few_rss_samples_fails():
    lines, ok = check_growth(FLAT_RSS, warmup=300, max_growth_mib=64)
    assert not ok and any(line.startswith("FAIL: rss_mib has 1 samples") for line in lines)


def test_nothing_measured_fails():
    assert not check_growth([], warmup=0, max_growth_mib=64)[1]


def test_cpu_server_rss_growth_fails():
    grow = [(n, {"rss_mib": 2000.0 + n}) for n in range(50, 301, 50)]
    lines, ok = check_growth(grow, warmup=100, max_growth_mib=64)
    assert not ok and any("rss_mib fitted growth" in line for line in lines)


def test_cuda_server_flat_passes():
    assert check_growth([cuda(n) for n in range(50, 301, 50)], warmup=100, max_growth_mib=64)[1]


def test_cuda_server_reserved_growth_fails():
    samples = [cuda(n, reserved=5000.0 + n) for n in range(50, 301, 50)]
    lines, ok = check_growth(samples, warmup=100, max_growth_mib=64)
    assert not ok and any("cuda_reserved_mib fitted growth" in line for line in lines)


def test_cuda_server_that_drops_cuda_samples_after_warmup_fails():
    samples = [cuda(50), cuda(100)] + [(n, {"rss_mib": 2000.0}) for n in range(150, 301, 50)]
    lines, ok = check_growth(samples, warmup=150, max_growth_mib=64)
    assert not ok and any(line.startswith("FAIL: cuda_reserved_mib has 0 samples") for line in lines)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
