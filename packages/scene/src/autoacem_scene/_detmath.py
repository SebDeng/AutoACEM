"""Deterministic scalar maths for the parameter draws: the same bits on every platform.

A view's spec and draws must be bit-identical wherever the package runs, so a data set made
on a Linux server is the one a Mac would make. Two things stand in the way:

- ``Generator.uniform`` computes ``low + range * u`` in NumPy's compiled C, which clang
  contracts to one fused multiply-add on macOS arm64 and the x86-64 Linux wheel rounds
  twice: 11-42 % of the draws differed by one ulp. :func:`uniform` draws the same
  ``rng.random()`` (the same stream consumption) and rounds twice, in Python.
- ``math.exp``, ``math.log``, ``**`` and ``math.cos`` / ``math.sin`` are the platform's
  libm: Apple's is not correctly rounded in 0.05-4 % of arguments, glibc nearly always
  is, and ``x ** 2`` is ``pow(x, 2)``, which Apple's libm rounds differently from
  ``x * x`` in 0.1 % of arguments.

The functions here use only IEEE-754 double +, -, *, / (each rounded on its own: CPython
evaluates one operation per bytecode, so nothing is fused) and exact scalings by powers of
two (``math.ldexp``, ``math.frexp``, the float's bit pattern), so they return the same bits
on every IEEE platform. They are ports of fdlibm 5.3 (its notice is below): ``exp`` (e_exp.c),
``log`` (e_log.c), ``sin`` and ``cos`` (s_sin.c, s_cos.c, k_sin.c, k_cos.c and the
medium-size reduction of e_rem_pio2.c) and ``asin`` (e_asin.c; ``math.sqrt`` is IEEE's
correctly rounded square root), each within one ulp of the exact value;
``exp10`` carries x ln 10 as a double-double (Dekker's product) into ``exp``.
``tests/test_detmath.py`` checks them against 50-digit ``decimal`` references and pins
exact values.

fdlibm's notice:

    Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
    Developed at SunSoft, a Sun Microsystems, Inc. business.
    Permission to use, copy, modify, and distribute this software is freely granted,
    provided that this notice is preserved.

They are scalar Python and cost about 1-3 microseconds a call, so they serve the few
hundred values a view draws, not the worlds' arrays (those still use NumPy's ufuncs and
differ between platforms by ulps).
"""

from __future__ import annotations

import math
import struct

__all__ = ["asin", "cos", "exp", "exp10", "hypot", "log", "loguniform", "sin", "uniform"]

_PACK = struct.Struct("<d")
_UNPACK = struct.Struct("<Q")


def _bits(x: float) -> int:
    """The IEEE-754 bit pattern of ``x`` as an unsigned 64-bit integer."""
    return _UNPACK.unpack(_PACK.pack(x))[0]


def _from_bits(b: int) -> float:
    return _PACK.unpack(_UNPACK.pack(b))[0]


def _words(hi: int, lo: int) -> float:
    """The double with high word ``hi`` and low word ``lo`` (fdlibm's constants)."""
    return _from_bits((hi << 32) | lo)


# --- uniform draws -------------------------------------------------------------------------


def uniform(rng: object, lo: float, hi: float) -> float:
    """``lo + (hi - lo) * u`` for one ``u = rng.random()``, rounded twice in Python.

    The stream consumption is ``Generator.uniform``'s (one double), and so is the value
    wherever NumPy's C rounds twice (x86-64); where it fuses the multiply-add (macOS
    arm64) one draw in 2.4-9 moves by one ulp."""
    lo, hi = float(lo), float(hi)
    return lo + (hi - lo) * float(rng.random())  # type: ignore[attr-defined]


def loguniform(rng: object, lo: float, hi: float) -> float:
    """``exp(log lo + (log hi - log lo) * u)`` for one ``u = rng.random()`` (0 < lo)."""
    a, b = log(float(lo)), log(float(hi))
    return exp(a + (b - a) * float(rng.random()))  # type: ignore[attr-defined]


def hypot(x: float, y: float) -> float:
    """sqrt(x^2 + y^2) from correctly rounded operations (``math.sqrt`` is IEEE's).

    ``math.hypot`` is CPython's own algorithm, which may change between versions, and
    ``numpy.hypot`` is the platform's libm (Apple's is not correctly rounded in 15 % of
    arguments); this one can overflow only where x^2 + y^2 does (1e154)."""
    x, y = float(x), float(y)
    return math.sqrt(x * x + y * y)


# --- exp (fdlibm e_exp.c) -------------------------------------------------------------------

_O_THRESHOLD = _words(0x40862E42, 0xFEFA39EF)  # 7.09782712893383973096e+02
_U_THRESHOLD = _words(0xC0874910, 0xD52D3051)  # -7.45133219101941108420e+02
_LN2_HI = _words(0x3FE62E42, 0xFEE00000)  # 6.93147180369123816490e-01
_LN2_LO = _words(0x3DEA39EF, 0x35793C76)  # 1.90821492927058770002e-10
_INV_LN2 = _words(0x3FF71547, 0x652B82FE)  # 1.44269504088896338700e+00
_P1 = _words(0x3FC55555, 0x5555553E)
_P2 = _words(0xBF66C16C, 0x16BEBD93)
_P3 = _words(0x3F11566A, 0xAF25DE2C)
_P4 = _words(0xBEBBBD41, 0xC5D26BF1)
_P5 = _words(0x3E663769, 0x72BEA4D0)


def exp(x: float) -> float:
    """e^x, within one ulp of the exact value, the same bits on every IEEE platform."""
    x = float(x)
    if math.isnan(x):
        return x
    hx = _bits(x) >> 32
    neg = hx >> 31
    hx &= 0x7FFFFFFF
    if hx >= 0x40862E42:  # |x| >= 709.78...
        if hx >= 0x7FF00000:  # +-inf (NaN handled above)
            return 0.0 if neg else x
        if x > _O_THRESHOLD:
            raise OverflowError("math range error")
        if x < _U_THRESHOLD:
            return 0.0
    k = 0
    hi = lo = 0.0
    if hx > 0x3FD62E42:  # |x| > 0.5 ln2: reduce, x = k ln2 + r
        if hx < 0x3FF0A2B2:  # and |x| < 1.5 ln2
            if neg:
                hi, lo, k = x + _LN2_HI, -_LN2_LO, -1
            else:
                hi, lo, k = x - _LN2_HI, _LN2_LO, 1
        else:
            k = int(_INV_LN2 * x + (-0.5 if neg else 0.5))  # truncates, as C's (int)
            t = float(k)
            hi = x - t * _LN2_HI  # exact: ln2_hi has 32 trailing zero bits
            lo = t * _LN2_LO
        x = hi - lo
    elif hx < 0x3E300000:  # |x| < 2^-28
        return 1.0 + x
    t = x * x
    c = x - t * (_P1 + t * (_P2 + t * (_P3 + t * (_P4 + t * _P5))))
    if k == 0:
        return 1.0 - ((x * c) / (c - 2.0) - x)
    y = 1.0 - ((lo - (x * c) / (2.0 - c)) - hi)
    return math.ldexp(y, k)  # exact for a normal result, one rounding for a subnormal


# --- log (fdlibm e_log.c) -------------------------------------------------------------------

_TWO54 = _words(0x43500000, 0x00000000)
_LG1 = _words(0x3FE55555, 0x55555593)
_LG2 = _words(0x3FD99999, 0x9997FA04)
_LG3 = _words(0x3FD24924, 0x94229359)
_LG4 = _words(0x3FCC71C5, 0x1D8E78AF)
_LG5 = _words(0x3FC74664, 0x96CB03DE)
_LG6 = _words(0x3FC39A09, 0xD078C69F)
_LG7 = _words(0x3FC2F112, 0xDF3E5244)


def log(x: float) -> float:
    """The natural logarithm of ``x`` > 0, within one ulp of the exact value, the same bits
    on every IEEE platform; ``ValueError`` for ``x`` <= 0, as ``math.log``."""
    x = float(x)
    if math.isnan(x) or x == math.inf:
        return x
    if not x > 0.0:
        raise ValueError("math domain error")
    k = 0
    b = _bits(x)
    hx = b >> 32
    if hx < 0x00100000:  # subnormal: scale up
        k -= 54
        x *= _TWO54
        b = _bits(x)
        hx = b >> 32
    lx = b & 0xFFFFFFFF
    k += (hx >> 20) - 1023
    hx &= 0x000FFFFF
    i = (hx + 0x95F64) & 0x100000
    x = _from_bits(((hx | (i ^ 0x3FF00000)) << 32) | lx)  # x or x/2 in [sqrt(2)/2, sqrt(2))
    k += i >> 20
    f = x - 1.0
    dk = float(k)
    if (0x000FFFFF & (2 + hx)) < 3:  # |f| < 2^-20
        if f == 0.0:
            return 0.0 if k == 0 else dk * _LN2_HI + dk * _LN2_LO
        r = f * f * (0.5 - 0.33333333333333333 * f)
        return f - r if k == 0 else dk * _LN2_HI - ((r - dk * _LN2_LO) - f)
    s = f / (2.0 + f)
    z = s * s
    i = hx - 0x6147A
    w = z * z
    j = 0x6B851 - hx
    t1 = w * (_LG2 + w * (_LG4 + w * _LG6))
    t2 = z * (_LG1 + w * (_LG3 + w * (_LG5 + w * _LG7)))
    i |= j
    r = t2 + t1
    if i > 0:
        hfsq = 0.5 * f * f
        if k == 0:
            return f - (hfsq - s * (hfsq + r))
        return dk * _LN2_HI - ((hfsq - (s * (hfsq + r) + dk * _LN2_LO)) - f)
    if k == 0:
        return f - s * (f - r)
    return dk * _LN2_HI - ((s * (f - r) - dk * _LN2_LO) - f)


# --- 10^x -----------------------------------------------------------------------------------

_LN10 = _words(0x40026BB1, 0xBBB55516)  # the double nearest ln 10
_LN10_LO = -2.1707562233822494e-16  # ln 10 - _LN10 (tests/test_detmath.py checks it)
_SPLIT = 134217729.0  # 2^27 + 1 (Veltkamp's split)


def _two_prod(a: float, b: float) -> tuple[float, float]:
    """(p, e) with p = fl(a b) and p + e = a b exactly (Dekker; no fused multiply-add)."""
    p = a * b
    c = _SPLIT * a
    ah = c - (c - a)
    al = a - ah
    c = _SPLIT * b
    bh = c - (c - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def exp10(x: float) -> float:
    """10^x, within about one ulp, the same bits on every IEEE platform; exact for the
    integers 0..22 (the powers of ten a double holds)."""
    x = float(x)
    if math.isnan(x) or abs(x) > 330.0:
        return exp(x * _LN10)  # NaN, 0 or overflow
    if 0.0 <= x <= 22.0 and x == int(x):
        return float(10 ** int(x))
    hi, lo = _two_prod(x, _LN10)
    lo += x * _LN10_LO
    y = exp(hi)
    return y + y * lo


# --- sin and cos (fdlibm s_sin.c, s_cos.c, k_sin.c, k_cos.c, e_rem_pio2.c) -------------------

_S1 = _words(0xBFC55555, 0x55555549)
_S2 = _words(0x3F811111, 0x1110F8A6)
_S3 = _words(0xBF2A01A0, 0x19C161D5)
_S4 = _words(0x3EC71DE3, 0x57B1FE7D)
_S5 = _words(0xBE5AE5E6, 0x8A2B9CEB)
_S6 = _words(0x3DE5D93A, 0x5ACFD57C)
_C1 = _words(0x3FA55555, 0x5555554C)
_C2 = _words(0xBF56C16C, 0x16C15177)
_C3 = _words(0x3EFA01A0, 0x19CB1590)
_C4 = _words(0xBE927E4F, 0x809C52AD)
_C5 = _words(0x3E21EE9E, 0xBDB4B1C4)
_C6 = _words(0xBDA8FAE9, 0xBE8838D4)
_INV_PIO2 = _words(0x3FE45F30, 0x6DC9C883)
_PIO2_1 = _words(0x3FF921FB, 0x54400000)
_PIO2_1T = _words(0x3DD0B461, 0x1A626331)
_PIO2_2 = _words(0x3DD0B461, 0x1A600000)
_PIO2_2T = _words(0x3BA3198A, 0x2E037073)
_PIO2_3 = _words(0x3BA3198A, 0x2E000000)
_PIO2_3T = _words(0x397B839A, 0x252049C1)

#: The largest |x| reduced here: fdlibm's medium range (high word 0x413921FB, about 2^20
#: pi/2 = 1.6e6; its comment says 2^19). Angles in radians stay far below it.
_TRIG_MAX = _words(0x413921FB, 0xFFFFFFFF)


def _kernel_sin(x: float, y: float, iy: int) -> float:
    if (_bits(x) >> 32) & 0x7FFFFFFF < 0x3E400000 and int(x) == 0:  # |x| < 2^-27
        return x
    z = x * x
    v = z * x
    r = _S2 + z * (_S3 + z * (_S4 + z * (_S5 + z * _S6)))
    if iy == 0:
        return x + v * (_S1 + z * r)
    return x - ((z * (0.5 * y - v * r) - y) - v * _S1)


def _kernel_cos(x: float, y: float) -> float:
    ix = (_bits(x) >> 32) & 0x7FFFFFFF
    if ix < 0x3E400000 and int(x) == 0:  # |x| < 2^-27
        return 1.0
    z = x * x
    r = z * (_C1 + z * (_C2 + z * (_C3 + z * (_C4 + z * (_C5 + z * _C6)))))
    if ix < 0x3FD33333:  # |x| < 0.3
        return 1.0 - (0.5 * z - (z * r - x * y))
    qx = 0.28125 if ix > 0x3FE90000 else _words(ix - 0x00200000, 0)  # x/4
    hz = 0.5 * z - qx
    a = 1.0 - qx
    return a - (hz - (z * r - x * y))


def _rem_pio2(x: float) -> tuple[int, float, float]:
    """(n, y0, y1): x = n pi/2 + y0 + y1 with |y0 + y1| <= pi/4, for |x| <= _TRIG_MAX."""
    hx = _bits(x) >> 32
    neg = hx >> 31
    ix = hx & 0x7FFFFFFF
    if ix < 0x4002D97C:  # |x| < 3 pi/4: n = +-1
        if not neg:
            z = x - _PIO2_1
            if ix != 0x3FF921FB:
                y0 = z - _PIO2_1T
                return 1, y0, (z - y0) - _PIO2_1T
            z -= _PIO2_2  # near pi/2: 33 + 33 + 53 bits of pi
            y0 = z - _PIO2_2T
            return 1, y0, (z - y0) - _PIO2_2T
        z = x + _PIO2_1
        if ix != 0x3FF921FB:
            y0 = z + _PIO2_1T
            return -1, y0, (z - y0) + _PIO2_1T
        z += _PIO2_2
        y0 = z + _PIO2_2T
        return -1, y0, (z - y0) + _PIO2_2T
    t = abs(x)
    n = int(t * _INV_PIO2 + 0.5)
    fn = float(n)
    r = t - fn * _PIO2_1
    w = fn * _PIO2_1T  # first round, good to 85 bits
    j = ix >> 20
    y0 = r - w
    if j - ((_bits(y0) >> 52) & 0x7FF) > 16:  # cancellation: a second round, 118 bits
        t = r
        w = fn * _PIO2_2
        r = t - w
        w = fn * _PIO2_2T - ((t - r) - w)
        y0 = r - w
        if j - ((_bits(y0) >> 52) & 0x7FF) > 49:  # a third, 151 bits
            t = r
            w = fn * _PIO2_3
            r = t - w
            w = fn * _PIO2_3T - ((t - r) - w)
            y0 = r - w
    y1 = (r - y0) - w
    return (-n, -y0, -y1) if neg else (n, y0, y1)


def _trig(x: float, cosine: bool) -> float:
    x = float(x)
    if not math.isfinite(x):
        return x - x  # NaN
    ix = (_bits(x) >> 32) & 0x7FFFFFFF
    if ix <= 0x3FE921FB:  # |x| <= pi/4
        return _kernel_cos(x, 0.0) if cosine else _kernel_sin(x, 0.0, 0)
    if abs(x) > _TRIG_MAX:
        raise ValueError(f"|x| > {_TRIG_MAX}: outside the range reduced here")
    n, y0, y1 = _rem_pio2(x)
    q = (n + (1 if cosine else 0)) & 3  # cos x = sin(x + pi/2)
    if q == 0:
        return _kernel_sin(y0, y1, 1)
    if q == 1:
        return _kernel_cos(y0, y1)
    if q == 2:
        return -_kernel_sin(y0, y1, 1)
    return -_kernel_cos(y0, y1)


def sin(x: float) -> float:
    """sin x (radians, |x| <= 1.6e6), within one ulp, the same bits everywhere."""
    return _trig(x, False)


def cos(x: float) -> float:
    """cos x (radians, |x| <= 1.6e6), within one ulp, the same bits everywhere."""
    return _trig(x, True)


# --- asin (fdlibm e_asin.c) -----------------------------------------------------------------

_PIO2_HI = _words(0x3FF921FB, 0x54442D18)  # 1.57079632679489655800e+00
_PIO2_LO = _words(0x3C91A626, 0x33145C07)  # 6.12323399573676603587e-17
_PIO4_HI = _words(0x3FE921FB, 0x54442D18)  # 7.85398163397448278999e-01
_PS0 = _words(0x3FC55555, 0x55555555)
_PS1 = _words(0xBFD4D612, 0x03EB6F7D)
_PS2 = _words(0x3FC9C155, 0x0E884455)
_PS3 = _words(0xBFA48228, 0xB5688F3B)
_PS4 = _words(0x3F49EFE0, 0x7501B288)
_PS5 = _words(0x3F023DE1, 0x0DFDF709)
_QS1 = _words(0xC0033A27, 0x1C8A2D4B)
_QS2 = _words(0x40002AE5, 0x9C598AC8)
_QS3 = _words(0xBFE6066C, 0x1B8D0159)
_QS4 = _words(0x3FB3B8C5, 0xB12E9282)


def _asin_r(t: float) -> tuple[float, float]:
    """fdlibm's rational approximation's numerator and denominator at t."""
    p = t * (_PS0 + t * (_PS1 + t * (_PS2 + t * (_PS3 + t * (_PS4 + t * _PS5)))))
    return p, 1.0 + t * (_QS1 + t * (_QS2 + t * (_QS3 + t * _QS4)))


def asin(x: float) -> float:
    """The arcsine of ``x`` in [-1, 1] (radians), within one ulp of the exact value, the
    same bits on every IEEE platform; ``ValueError`` outside [-1, 1], as ``math.asin``."""
    x = float(x)
    if math.isnan(x):
        return x
    b = _bits(x)
    hx = b >> 32
    ix = hx & 0x7FFFFFFF
    if ix >= 0x3FF00000:  # |x| >= 1
        if ix == 0x3FF00000 and b & 0xFFFFFFFF == 0:  # +-1: +-pi/2
            return x * _PIO2_HI + x * _PIO2_LO
        raise ValueError("math domain error")
    if ix < 0x3FE00000:  # |x| < 0.5
        if ix < 0x3E400000:  # |x| < 2^-27
            return x
        p, q = _asin_r(x * x)
        return x + x * (p / q)
    w = 1.0 - abs(x)  # 0.5 <= |x| < 1
    t = w * 0.5
    p, q = _asin_r(t)
    s = math.sqrt(t)
    if ix >= 0x3FEF3333:  # |x| > 0.975
        t = _PIO2_HI - (2.0 * (s + s * (p / q)) - _PIO2_LO)
    else:
        w = _from_bits(_bits(s) & 0xFFFFFFFF00000000)  # s with its low word cleared
        c = (t - w * w) / (s + w)
        r = p / q
        p = 2.0 * s * r - (_PIO2_LO - 2.0 * c)
        q = _PIO4_HI - 2.0 * w
        t = _PIO4_HI - (p - q)
    return t if hx >> 31 == 0 else -t
