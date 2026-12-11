import numpy as np

from gait.features.nonlinear import dfa_alpha, sample_entropy


def _pink(n, rng):
    # 1/f gürültü (spektral yöntem)
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec = (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) / np.sqrt(f)
    return np.fft.irfft(spec, n)


def test_dfa_known_exponents():
    rng = np.random.default_rng(0)
    white = [dfa_alpha(rng.normal(size=1000)) for _ in range(5)]
    brown = [dfa_alpha(np.cumsum(rng.normal(size=1000))) for _ in range(5)]
    pink = [dfa_alpha(_pink(1000, rng)) for _ in range(5)]
    assert abs(np.mean(white) - 0.5) < 0.1
    assert abs(np.mean(pink) - 1.0) < 0.15
    assert abs(np.mean(brown) - 1.5) < 0.15


def test_dfa_short_series_is_nan():
    assert np.isnan(dfa_alpha(np.ones(10)))


def test_sampen_regular_lower_than_random():
    rng = np.random.default_rng(1)
    t = np.arange(300)
    regular = np.sin(2 * np.pi * t / 10) + 0.01 * rng.normal(size=300)
    random = rng.normal(size=300)
    assert sample_entropy(regular) < 0.5 < sample_entropy(random)
    assert 1.8 < sample_entropy(random) < 2.6          # beyaz gürültü, m=2, r=0.2 → ≈2.2
