"""The draw path's maths gives the same bits on every platform (``autoacem_scene._detmath``).

Its functions are checked against 50-digit ``decimal`` references (pure software, so the
same everywhere), and a few results and drawn specs are pinned to exact values: these
hold on every IEEE platform, not only the one that recorded them.
"""

from __future__ import annotations

import ast
import decimal
import hashlib
import inspect
import math
import random
from typing import Any

import numpy as np
import pytest

from autoacem_scene import _detmath as dm
from autoacem_scene import detectors, labels, render
from autoacem_scene.render import render_view as _render_view  # noqa: F401

D = decimal.Decimal
_CTX = decimal.Context(prec=50)


def _pi() -> decimal.Decimal:
    """pi to 60 digits (the series of the ``decimal`` documentation's recipe)."""
    with decimal.localcontext(decimal.Context(prec=65)):
        lasts, t, s, n, na, d, da = D(0), D(3), D(3), 1, 0, 0, 24
        while s != lasts:
            lasts = s
            n, na = n + na, na + 8
            d, da = d + da, da + 32
            t = (t * n) / d
            s += t
        return +s


_PI = _pi()


def _trig_ref(x: float, cosine: bool) -> decimal.Decimal:
    """sin or cos of ``x`` to 50 digits: reduced mod 2 pi, then the Taylor series."""
    with decimal.localcontext(decimal.Context(prec=65)):
        y = D(x)
        y -= 2 * _PI * (y / (2 * _PI)).to_integral_value(rounding=decimal.ROUND_FLOOR)
        term = D(1) if cosine else y
        s, i, lasts = term, (0 if cosine else 1), D(0)
        while s != lasts:
            lasts = s
            i += 2
            term = -term * y * y / ((i - 1) * i)
            s += term
        return _CTX.plus(s)


def _asin_ref(x: float) -> decimal.Decimal:
    """asin of ``x`` to 50 digits: Newton's iteration on the Taylor sine and cosine from
    ``math.asin`` (16 digits; each step doubles them)."""
    with decimal.localcontext(decimal.Context(prec=70)):
        y, target = D(math.asin(x)), D(x)
        for _ in range(4):
            y -= (_trig_ref(float(y), False) if False else _series(y, False) - target) / (
                _series(y, True))
        return _CTX.plus(y)


def _series(y: decimal.Decimal, cosine: bool) -> decimal.Decimal:
    """sin or cos of a small decimal ``y`` (|y| <= pi/2) by its Taylor series."""
    term = D(1) if cosine else y
    s, i, lasts = term, (0 if cosine else 1), D(0)
    while s != lasts:
        lasts = s
        i += 2
        term = -term * y * y / ((i - 1) * i)
        s += term
    return s


def _ulps(y: float, ref: decimal.Decimal) -> float:
    return float(abs(D(y) - ref) / D(math.ulp(y)))


_R = random.Random(20261017)  # Python's own generator and arithmetic: the same everywhere
_CASES: dict[str, tuple[Any, Any, list[float], float, float]] = {
    # name: (function, 50-digit reference, inputs, max ulps, least correctly rounded share)
    "exp": (dm.exp, lambda x: _CTX.exp(D(x)),
            [_R.uniform(-700.0, 700.0) for _ in range(600)]
            + [_R.uniform(-2.0, 2.0) for _ in range(600)], 1.0, 0.85),
    "log": (dm.log, lambda x: _CTX.ln(D(x)),
            [math.ldexp(_R.uniform(0.5, 1.0), _R.randint(-1070, 1020)) for _ in range(600)]
            + [_R.uniform(0.5, 2.0) for _ in range(600)], 1.0, 0.93),
    "exp10": (dm.exp10, lambda x: _CTX.power(D(10), D(x)),
              [_R.uniform(-300.0, 300.0) for _ in range(400)]
              + [_R.uniform(-2.0, 2.0) for _ in range(400)], 1.5, 0.7),
    "sin": (dm.sin, lambda x: _trig_ref(x, False),
            [_R.uniform(-7.0, 7.0) for _ in range(600)]
            + [_R.uniform(-1e5, 1e5) for _ in range(200)], 1.0, 0.94),
    "cos": (dm.cos, lambda x: _trig_ref(x, True),
            [_R.uniform(-7.0, 7.0) for _ in range(600)]
            + [_R.uniform(-1e5, 1e5) for _ in range(200)], 1.0, 0.94),
    "asin": (dm.asin, _asin_ref,
             [_R.uniform(-1.0, 1.0) for _ in range(500)] + [_R.uniform(0.97, 0.9999)
              for _ in range(150)] + [_R.uniform(-1e-3, 1e-3) for _ in range(100)], 1.0, 0.9),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(_CASES))
def test_within_an_ulp_of_the_exact_value(name: str) -> None:
    """Each function stays within its bound of a 50-digit reference (fdlibm's: under one
    ulp; 10^x under 1.5), and most results are the correctly rounded double."""
    f, ref, xs, bound, share = _CASES[name]
    errs = [_ulps(f(x), ref(x)) for x in xs]
    assert max(errs) < bound, (name, max(errs))
    exact = sum(f(x) == float(ref(x)) for x in xs) / len(xs)
    assert exact >= share, (name, exact)


#: Exact results, the same on every IEEE platform (float.hex), each within an ulp of the
#: exact value (test above).
_PINNED = {
    ("exp", 1.0): "0x1.5bf0a8b14576ap+1",
    ("exp", -0.3): "0x1.7b4c869c37c05p-1",
    ("exp", 700.0): "0x1.d945df4f8ec8ep+1009",
    ("exp", -740.0): "0x0.0000000000055p-1022",
    ("log", 0.1): "-0x1.26bb1bbb55515p+1",
    ("log", 5e-324): "-0x1.74385446d71c3p+9",
    ("log", 1.0000001): "0x1.ad7f2847b6492p-24",
    ("exp10", 0.15): "0x1.699c0f7e86e10p+0",
    ("exp10", -0.35): "0x1.c9676c6fcaf20p-2",
    ("exp10", 1.0): "0x1.4000000000000p+3",
    ("sin", 3.0): "0x1.210386db6d55bp-3",
    ("sin", 100.0): "-0x1.03425b78c4db8p-1",
    ("cos", 1.0): "0x1.14a280fb5068cp-1",
    ("cos", 100.0): "0x1.b981dbf665fdfp-1",
    ("asin", 0.3): "0x1.380159e14f6ffp-2",
    ("asin", -0.7): "-0x1.8d00e692afd95p-1",
    ("asin", 0.98): "0x1.5ed690583be07p+0",
    ("asin", 1e-9): "0x1.12e0be826d695p-30",
}


@pytest.mark.parametrize(("name", "x"), sorted(_PINNED))
def test_pinned_results(name: str, x: float) -> None:
    assert getattr(dm, name)(x).hex() == _PINNED[(name, x)]


def test_special_values() -> None:
    assert dm.exp(0.0) == 1.0 and dm.log(1.0) == 0.0 and dm.exp10(0.0) == 1.0
    assert dm.exp(-math.inf) == 0.0 and dm.exp(math.inf) == math.inf
    assert dm.exp(-800.0) == 0.0 and math.isnan(dm.exp(math.nan))
    assert dm.log(math.inf) == math.inf and math.isnan(dm.log(math.nan))
    assert dm.exp10(22.0) == 1e22 and dm.exp10(-400.0) == 0.0
    assert dm.sin(0.0) == 0.0 and dm.cos(0.0) == 1.0
    assert dm.asin(1.0) == math.pi / 2 and dm.asin(-1.0) == -math.pi / 2
    assert dm.asin(0.0) == 0.0 and math.copysign(1.0, dm.asin(-0.0)) == -1.0
    assert math.isnan(dm.asin(math.nan))
    for bad in (1.0 + 2**-52, -2.0, math.inf):
        with pytest.raises(ValueError):
            dm.asin(bad)
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError):
            dm.log(bad)
    with pytest.raises(OverflowError):
        dm.exp(710.0)
    with pytest.raises(ValueError):
        dm.sin(1e7)
    assert dm.hypot(3.0, 4.0) == 5.0


def test_ln10_split_is_exact() -> None:
    """exp10's ln 10 is the double nearest it plus the remainder to 50 digits."""
    ln10 = _CTX.ln(D(10))
    assert dm._LN10 == float(ln10)
    assert dm._LN10_LO == float(ln10 - D(dm._LN10))


def test_uniform_draws_what_generator_uniform_draws() -> None:
    """One double from the stream, as Generator.uniform; the value lo + (hi - lo) u rounded
    twice, which is Generator.uniform's wherever NumPy's C does not fuse it (x86-64)."""
    for lo, hi in ((0.3, 2.0), (-math.pi, math.pi), (1e-6, 3.0), (5.0, 5.0 + 1e-9)):
        a, b, c = (np.random.default_rng(11) for _ in range(3))
        v = dm.uniform(a, lo, hi)
        u = b.random()
        assert v == lo + (hi - lo) * u
        c.uniform(lo, hi)
        assert a.bit_generator.state == c.bit_generator.state
        if lo > 0.0:
            w = dm.loguniform(a, lo, hi)
            assert lo <= w <= hi * (1.0 + 1e-15)
            assert w == dm.exp(dm.log(lo) + (dm.log(hi) - dm.log(lo)) * b.random())


def test_the_draws_and_the_noise_square_by_products() -> None:
    """``x ** 2`` of a Python float is libm's ``pow``, which Apple's rounds otherwise than
    ``x * x`` in 0.1 % of arguments: the view (``render``), the noise and its variance
    (``detectors``) and the labels' filter terms write their squares as products."""
    sources = [inspect.getsource(m) for m in (render, detectors, dm)]
    sources.append(inspect.getsource(labels._pole_power.__wrapped__))
    squares = [(src.splitlines()[0][:40], n.lineno) for src in sources
               for n in ast.walk(ast.parse(src))
               if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow)
               and isinstance(n.right, ast.Constant) and n.right.value == 2]  # fmt: skip
    assert not squares, squares


def test_the_direction_table_is_the_same_on_every_platform() -> None:
    """The bend contours' orientation average rests on a fixed table of beam directions:
    its uniforms rounded in two NumPy passes and its arcsine ``_detmath``'s. ``np.arcsin``
    is the platform's: NumPy's AVX2 and AVX-512 kernels differ in 309 of 4096 probes,
    and on macOS arm64 it differs from fdlibm in 143 of the table's 1536 float64 arcsines,
    though not once in the float32 table."""
    from autoacem_scene import contours

    tx, ty = contours._directions()
    assert tx.dtype == ty.dtype == np.float32 and tx.shape == ty.shape == (1536,)
    assert hashlib.sha256(tx.tobytes() + ty.tobytes()).hexdigest()[:16] == "5a6a51799560b5c6"
