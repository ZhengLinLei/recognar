"""Synthesise the promo soundtrack: score + sound effects, locked to promo.html's timeline.

Every scene has its own section (key, instruments, groove) that starts on the scene cut,
and every on-screen action (a label appearing, typing, an alert, a wipe) has its own
sound. Nothing is sampled and there is no voice.

Usage: python music.py out.wav
"""

import sys
import wave

import numpy as np

SR = 44100
DUR = 72.0
N = int(SR * DUR)
BPM = 108
BEAT = 60 / BPM
RNG = np.random.default_rng(2026)

# scene starts (seconds), copied from SC / WIPES in promo.html
S1, S2, S3, S4, S5, S6, S7, S8, S9, S10 = 0.0, 6.2, 13.4, 20.2, 29.6, 39.0, 48.6, 56.0, 61.0, 65.4
WIPES = [6.2, 13.4, 20.2, 29.6, 39.0, 48.6, 61.0, 65.4]

BUS = {k: np.zeros((N, 2)) for k in ("music", "drums", "sfx")}


# ---------------------------------------------------------------- basics
def mtof(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def ts(d: float) -> np.ndarray:
    return np.arange(int(d * SR)) / SR


def env(d: float, a: float, decay: float) -> np.ndarray:
    k = ts(d)
    return np.minimum(1, k / max(a, 1e-4)) * np.exp(-k / decay)


def put(bus: str, sig: np.ndarray, start: float, gain: float = 1.0, pan: float = 0.0) -> None:
    i = int(start * SR)
    if i < 0:
        sig, i = sig[-i:], 0
    if i >= N or len(sig) == 0:
        return
    sig = sig[: N - i] * gain
    pan = float(np.clip(pan, -1, 1))
    BUS[bus][i : i + len(sig), 0] += sig * np.sqrt((1 - pan) / 2)
    BUS[bus][i : i + len(sig), 1] += sig * np.sqrt((1 + pan) / 2)


def onepole(x: np.ndarray, cut: np.ndarray | float) -> np.ndarray:
    """Low-pass with a (possibly moving) cutoff in Hz. Only used on short sounds."""
    c = np.broadcast_to(np.asarray(cut, dtype=float), x.shape)
    a = 1 - np.exp(-2 * np.pi * c / SR)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc += a[i] * (x[i] - acc)
        y[i] = acc
    return y


def noise(d: float, seed: int | None = None) -> np.ndarray:
    g = np.random.default_rng(seed) if seed is not None else RNG
    return g.standard_normal(int(d * SR))


def hp(x: np.ndarray) -> np.ndarray:
    return np.diff(x, prepend=0.0)


# ---------------------------------------------------------------- instruments
def piano(m: float, d: float = 1.6) -> np.ndarray:
    f, k = mtof(m), ts(d)
    x = sum(
        np.sin(2 * np.pi * f * h * np.sqrt(1 + 0.0004 * h * h) * k)
        * np.exp(-k * (1.2 + 1.6 * h))
        / h
        for h in range(1, 7)
    )
    hammer = onepole(noise(0.01), 3000) * 0.3
    x[: len(hammer)] += hammer
    return x * np.minimum(1, k / 0.003)


def marimba(m: float, d: float = 0.7) -> np.ndarray:
    f, k = mtof(m), ts(d)
    return (
        np.sin(2 * np.pi * f * k) * np.exp(-k * 7)
        + 0.35 * np.sin(2 * np.pi * f * 3.93 * k) * np.exp(-k * 30)
    ) * np.minimum(1, k / 0.002)


def bell(m: float, d: float = 1.8) -> np.ndarray:
    f, k = mtof(m), ts(d)
    parts = ((1, 1, 2.2), (2.0, 0.5, 3.5), (2.76, 0.35, 5), (5.4, 0.2, 9))
    return sum(
        a * np.sin(2 * np.pi * f * r * k) * np.exp(-k * dk) for r, a, dk in parts
    ) * np.minimum(1, k / 0.002)


def pluck(m: float, d: float = 0.5) -> np.ndarray:
    f, k = mtof(m), ts(d)
    return sum(np.sin(2 * np.pi * f * h * k) * np.exp(-k * (6 + 5 * h)) / h for h in range(1, 5))


def pad(ch: list[int], d: float, bright: float = 0.35) -> np.ndarray:
    k = ts(d)
    x = np.zeros(len(k))
    for m in ch:
        for det in (-0.07, 0.0, 0.07):
            f = mtof(m + det)
            x += sum(
                np.sin(2 * np.pi * f * h * k + RNG.uniform(0, 6.28)) * bright ** (h - 1) / h
                for h in range(1, 5)
            )
    shape = np.minimum(1, k / 0.5) * np.minimum(1, np.maximum(0, (d - k) / 0.6))
    return x * shape / (3 * len(ch))


def bass(m: float, d: float) -> np.ndarray:
    f, k = mtof(m), ts(d)
    x = np.sin(2 * np.pi * f * k) + 0.3 * np.sin(4 * np.pi * f * k)
    return (
        x
        * np.minimum(1, k / 0.006)
        * np.exp(-k * 2.5)
        * np.minimum(1, np.maximum(0, (d - k) / 0.03))
    )


def kick(v: float = 1.0) -> np.ndarray:
    k = ts(0.4)
    return v * np.sin(2 * np.pi * (46 + 85 * np.exp(-k * 32)) * k) * np.exp(-k * 8)


def snare(v: float = 1.0, brush: bool = False) -> np.ndarray:
    k = ts(0.3)
    body = np.sin(2 * np.pi * 190 * k) * np.exp(-k * 35)
    n = noise(0.3) * np.exp(-k * (12 if brush else 22))
    if brush:
        n = onepole(n, 4500)
    return v * (0.5 * body + n)


def hat(v: float = 1.0, open_: bool = False) -> np.ndarray:
    d = 0.45 if open_ else 0.1
    k = ts(d)
    freqs = (3080, 4310, 5540, 6020, 7350, 8250)
    metal = sum(np.sign(np.sin(2 * np.pi * f * k + RNG.uniform(0, 6.28))) for f in freqs) / 6
    x = hp(hp(0.6 * metal + 0.4 * noise(d)))
    return v * x * env(d, 0.0008, 0.16 if open_ else 0.026)


def shaker(v: float = 1.0) -> np.ndarray:
    k = ts(0.09)
    return v * hp(noise(0.09)) * np.sin(np.pi * np.minimum(1, k / 0.09)) ** 2


def human(t: float, spread: float = 0.006) -> tuple[float, float]:
    return t + RNG.normal(0, spread), RNG.uniform(0.6, 1.0)


# ---------------------------------------------------------------- sound effects
def whoosh(d: float = 0.64, up: bool = True, top: float = 5300) -> np.ndarray:
    k = ts(d)
    shape = np.sin(np.pi * k / d) ** 2
    cut = (300 + (top - 300) * (k / d) ** 1.5) if up else (top - (top - 300) * (k / d) ** 0.7)
    return onepole(noise(d), cut) * shape * 2.2


def blip(m0: float, m1: float, d: float = 0.12) -> np.ndarray:
    k = ts(d)
    f = mtof(m0) * (mtof(m1) / mtof(m0)) ** (k / d)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(d, 0.002, d / 3)


def click(f: float = 2400, v: float = 1.0) -> np.ndarray:
    k = ts(0.03)
    return v * (
        np.sin(2 * np.pi * f * k) * np.exp(-k * 250) + 0.4 * hp(noise(0.03)) * np.exp(-k * 400)
    )


def thud(v: float = 1.0) -> np.ndarray:
    k = ts(0.6)
    return v * (
        np.sin(2 * np.pi * (38 + 60 * np.exp(-k * 20)) * k) * np.exp(-k * 5)
        + 0.3 * onepole(noise(0.6), 400) * np.exp(-k * 12)
    )


def footstep(heavy: bool = False) -> np.ndarray:
    k = ts(0.09)
    return onepole(noise(0.09), 900 if heavy else 1500) * np.exp(-k * 45) * (1.4 if heavy else 1.0)


def alert_tone(base: float) -> np.ndarray:
    return np.concatenate(
        [blip(base, base, 0.14), np.zeros(int(0.04 * SR)), blip(base - 4, base - 4, 0.2)]
    )


def scrape(d: float = 0.6) -> np.ndarray:
    k = ts(d)
    grain = noise(d) * (0.6 + 0.4 * np.sign(np.sin(2 * np.pi * 38 * k)))
    return onepole(grain, 700 + 500 * np.sin(np.pi * k / d)) * np.sin(np.pi * k / d) * 2


def tick(v: float = 1.0, hi: bool = True) -> np.ndarray:
    return click(3200 if hi else 2100, v) * 0.8


def impact(t: float, chord: list[int]) -> None:
    put("sfx", thud(1.0), t, 0.9)
    tail = onepole(noise(1.5), 2500) * np.exp(-ts(1.5) * 3)
    put("sfx", tail, t, 0.06)
    for i, m in enumerate(chord):
        put("music", piano(m, 3.0), t + i * 0.012, 0.22, -0.3 + 0.3 * i)
        put("music", bell(m + 24, 2.5), t + 0.02, 0.05, 0.2)


# ---------------------------------------------------------------- score helpers
def chords_section(
    t0: float, t1: float, prog: list[list[int]], beats_per: int, vol: float, bright: float = 0.35
) -> list[tuple[float, list[int]]]:
    """Pad under a progression; returns (time, chord) slots for other parts."""
    slots = []
    t, i = t0, 0
    while t < t1 - 0.05:
        d = min(beats_per * BEAT, t1 - t)
        ch = prog[i % len(prog)]
        put("music", pad(ch, d + 0.4, bright), t, vol)
        slots.append((t, ch))
        t += beats_per * BEAT
        i += 1
    return slots


def bassline(
    slots: list[tuple[float, list[int]]], t1: float, pattern: list[float], vol: float
) -> None:
    for t, ch in slots:
        for j, off in enumerate(pattern):
            st = t + off * BEAT
            if st >= t1:
                break
            nxt = pattern[j + 1] if j + 1 < len(pattern) else 4
            put("music", bass(ch[0] - 24, (nxt - off) * BEAT * 0.9), st, vol)


def arp(
    slots: list[tuple[float, list[int]]],
    t1: float,
    inst,
    step: float,
    order: list[int],
    vol: float,
    octave: int = 12,
    swing: float = 0.0,
    skip: float = 0.0,
    pan: float = 0.3,
) -> None:
    for t, ch in slots:
        tones = [ch[0], ch[1], ch[2], ch[0] + 12, ch[1] + 12]
        n = int(4 / step)
        for j in range(n):
            st = t + j * step * BEAT + (swing * step * BEAT if j % 2 else 0)
            if st >= t1 - 0.02:
                break
            if skip and RNG.random() < skip:
                continue
            m = tones[order[j % len(order)]] + octave
            st, v = human(st, 0.004)
            put("music", inst(m), st, vol * v, pan if j % 2 else -pan)


def drums(
    t0: float,
    t1: float,
    kicks: list[float],
    snares: list[float],
    hats: float,
    vol: float,
    brush: bool = False,
    open_every: int = 0,
    swing: float = 0.0,
    shakers: bool = False,
) -> None:
    bar = 0
    t = t0
    while t < t1 - 0.05:
        for b in kicks:
            st = t + b * BEAT
            if st < t1:
                put("drums", kick(RNG.uniform(0.85, 1.0)), st, vol)
        for b in snares:
            st, v = human(t + b * BEAT)
            if st < t1:
                put("drums", snare(v, brush), st, vol * 0.35)
        if hats:
            n = int(4 / hats)
            for j in range(n):
                st = t + j * hats * BEAT + (swing * hats * BEAT if j % 2 else 0)
                st, v = human(st)
                if st >= t1:
                    break
                acc = 1.0 if j % 2 else 0.55
                op = bool(open_every) and j == n - 1 and bar % open_every == open_every - 1
                put("drums", hat(v * acc, op), st, vol * (0.22 if op else 0.17), 0.25)
        if shakers:
            for j in range(16):
                st, v = human(t + j * BEAT / 4, 0.004)
                if st < t1:
                    put("drums", shaker(v * (1 if j % 4 == 2 else 0.5)), st, vol * 0.12, -0.3)
        t += 4 * BEAT
        bar += 1


# chord names (MIDI, around middle C)
C, Dm, Em, F, G, Am, Bb, A_, D_ = (
    [60, 64, 67],
    [62, 65, 69],
    [64, 67, 71],
    [65, 69, 72],
    [67, 71, 74],
    [57, 60, 64],
    [58, 62, 65],
    [57, 61, 64],
    [62, 66, 69],
)


# ================================================================ score + effects
# --- S1 cold open: almost silent, two piano statements, the word "forget." dissolves
put("music", pad([45, 52, 60, 64], 4.2, 0.25), 0.0, 0.5)
for i, m in enumerate([57, 64, 72]):
    put("music", piano(m, 2.5), 0.25 + i * 0.03, 0.2)
put("sfx", thud(0.5), 0.25, 0.4)
for i, m in enumerate([50, 57, 65]):
    put("music", piano(m, 2.5), 1.3 + i * 0.03, 0.2)
put("sfx", thud(0.5), 1.3, 0.4)
for i, m in enumerate([88, 86, 84, 83, 81, 79, 76]):  # one falling note per fading letter
    put("music", bell(m, 1.2), 2.5 + i * 0.12, 0.06, -0.5 + i * 0.15)
put("sfx", whoosh(0.5, up=True), 3.55, 0.035)
impact(4.0, [48, 55, 64, 72])
put("music", pad([48, 55, 64, 67], 2.6, 0.3), 4.0, 0.6)
put("music", bell(84, 2.0), 4.5, 0.06)

# --- S2 the problem: tense D minor, a clock-like pulse, the dog is "lost" and becomes a stranger
sl = chords_section(S2, S3, [Dm, Bb, Dm, A_], 4, 0.55, 0.3)
bassline(sl, S3, [0, 1.5, 2, 3.5], 0.35)
for j in range(int((S3 - S2) / (BEAT / 2))):
    st, v = human(S2 + j * BEAT / 2, 0.003)
    put("drums", tick(v * (1 if j % 2 == 0 else 0.5), hi=j % 4 == 0), st, 0.09)
put("sfx", blip(72, 79, 0.12), S2 + 1.4, 0.18)  # DOG #7 label
put("sfx", blip(76, 64, 0.35), S2 + 3.1, 0.15)  # track lost
put("sfx", thud(0.7), S2 + 4.6, 0.5)  # "New stranger."
put("sfx", alert_tone(75), S2 + 5.0, 0.13)  # DOG #12 · NEW?
put("music", bell(74, 1.6), S2 + 5.0, 0.04)
put("music", bell(75, 1.6), S2 + 5.02, 0.04)  # deliberate clash

# --- S3 enrolment: bright C major, piano arpeggio, every tap on the phone is audible
sl = chords_section(S3, S4, [C, G, Am, F], 4, 0.4, 0.4)
arp(sl, S4, piano, 0.5, [0, 2, 1, 3, 2, 4, 1, 2], 0.09, 0)
put("sfx", whoosh(0.45, up=False), S3 + 0.05, 0.035)  # phone slides in
for i, m in enumerate([79, 83, 86]):  # three photos pop in
    put("sfx", blip(m - 5, m, 0.08), S3 + 1.0 + i * 0.25, 0.13)
for i in range(3):  # typing "Ana"
    put("sfx", click(RNG.uniform(1700, 2300), 1.0), S3 + 2.1 + (i + 1) * 0.5 / 3 - 0.02, 0.25)
put("sfx", click(1400), S3 + 3.3, 0.3)  # access toggle
put("sfx", blip(88, 88, 0.05), S3 + 3.36, 0.08)
put("sfx", click(1100), S3 + 4.1, 0.35)  # Save
for i, m in enumerate([72, 76, 79, 84]):  # Saved ✓
    put("sfx", bell(m, 1.2), S3 + 4.35 + i * 0.07, 0.07, -0.3 + 0.2 * i)

# --- S4 people: the groove starts; footsteps; known people chime, the stranger trips the alarm
sl = chords_section(S4, S5, [F, C, G, Am], 4, 0.4, 0.35)
bassline(sl, S5, [0, 0.75, 1.5, 2.5, 3], 0.4)
arp(sl, S5, pluck, 1.0, [3, 1, 2, 0], 0.12, 12, skip=0.15)
drums(S4, S5, [0, 1.5, 2], [1, 3], 0.5, 0.9, open_every=2)
for a, b, heavy in ((0.3, 1.8, False), (1.4, 3.0, False), (4.0, 5.7, True)):
    t = a
    while t < b:
        put("sfx", footstep(heavy), S4 + t + RNG.normal(0, 0.01), 0.35 if heavy else 0.25, -0.2)
        t += 0.35
put("sfx", blip(76, 83, 0.1), S4 + 1.3, 0.15)  # ANA · ALLOWED
put("sfx", blip(81, 76, 0.1), S4 + 1.4, 0.1)
put("sfx", blip(74, 79, 0.1), S4 + 2.8, 0.15)  # LEO
put("sfx", blip(79, 86, 0.1), S4 + 2.9, 0.1)
put("sfx", alert_tone(82), S4 + 5.4, 0.15)  # UNKNOWN PERSON
for i in range(3):  # ALERT SENT banner
    put("sfx", blip(86, 86, 0.16), S4 + 6.2 + i * 0.4, 0.09)
    put("sfx", blip(81, 81, 0.16), S4 + 6.4 + i * 0.4, 0.09)

# --- S5 pets: playful G major, swung marimba; the music stops for "NEXT DAY"
nd0, nd1 = S5 + 4.4, S5 + 5.6
sl = chords_section(S5, nd0, [G, D_, Em, C], 4, 0.35, 0.4)
arp(sl, nd0, marimba, 0.5, [0, 2, 4, 2, 1, 3, 0, 2], 0.12, 12, swing=0.33)
bassline(sl, nd0, [0, 2, 2.5], 0.35)
drums(S5, nd0, [0, 2], [1, 3], 0.5, 0.8, brush=True, swing=0.33)
for i in range(3):
    put("sfx", tick(0.8), S5 + 0.9 + i * 0.2, 0.12)  # grey "DOG" labels
put("sfx", blip(79, 86, 0.1), S5 + 2.0, 0.15)  # JACK
put("sfx", blip(86, 91, 0.08), S5 + 2.1, 0.1)
put("sfx", whoosh(0.4, up=False), nd0 - 0.15, 0.035)
for i in range(5):  # a clock in the dark
    put("sfx", tick(0.9, hi=i % 2 == 0), nd0 + 0.1 + i * 0.25, 0.2)
put("music", bell(79, 1.5), nd0 + 0.15, 0.05)
sl = chords_section(nd1, S6, [C, G, Am, F], 4, 0.38, 0.45)
arp(sl, S6, marimba, 0.5, [0, 1, 2, 4, 3, 2, 1, 0], 0.13, 12, swing=0.33)
bassline(sl, S6, [0, 1.5, 2.5], 0.35)
drums(nd1, S6, [0, 2.5], [1, 3], 0.5, 0.8, brush=True, swing=0.33, open_every=1)
for i, m in enumerate([79, 84, 88, 91]):  # JACK · SEEN YESTERDAY
    put("sfx", bell(m, 1.0), S5 + 6.9 + i * 0.06, 0.06)

# --- S6 things: curious A minor, sparse; two hours fly by; a chair is dragged
sk0, sk1 = S6 + 2.9, S6 + 4.5
sl = chords_section(S6, sk0, [Am, Em], 4, 0.35, 0.3)
arp(sl, sk0, marimba, 1.0, [0, 3, 1, 4], 0.11, 12, skip=0.2)
drums(S6, sk0, [0], [], 0, 0.7, shakers=True)
for i in range(4):  # CHAIR 1..4
    put("sfx", marimba(84 + [0, 2, 4, 7][i], 0.4), S6 + 0.6 + i * 0.2, 0.1)
put("sfx", thud(0.8), sk0, 0.45)  # +2 HOURS
t, gap = sk0 + 0.05, 0.25
while t < sk1 - 0.05:  # clock speeding up
    put("sfx", tick(0.9, hi=True), t, 0.15)
    t += gap
    gap = max(0.05, gap * 0.85)
put("sfx", scrape(0.6), S6 + 3.3, 0.35, -0.4)  # chair 3 moved
put("sfx", whoosh(0.5, up=False), sk1 - 0.3, 0.035)
sl = chords_section(sk1, S7, [F, C, Dm, G], 4, 0.38, 0.35)
arp(sl, S7, marimba, 0.5, [0, 2, 1, 3], 0.11, 12)
drums(sk1, S7, [0, 2], [3], 1.0, 0.75, shakers=True)
for i in range(4):  # labels update
    if i == 2:
        put("sfx", alert_tone(79), S6 + 4.6 + i * 0.15, 0.12)  # CHAIR 3 · MOVED
    else:
        put("sfx", marimba(79 + i * 2, 0.4), S6 + 4.6 + i * 0.15, 0.1)
put("sfx", alert_tone(84), S6 + 5.6, 0.12)  # BACKPACK · NEW

# --- S7 alerts: the fullest section; each notification has its own chime
sl = chords_section(S7, S8, [F, G, Am, C], 4, 0.4, 0.4)
bassline(sl, S8, [0, 0.5, 1.5, 2, 2.5, 3.5], 0.4)
arp(sl, S8, piano, 0.5, [0, 1, 2, 3, 2, 1, 4, 2], 0.08, 0)
drums(S7, S8, [0, 1, 2, 3], [1, 3], 0.25, 0.85, open_every=1)
put("sfx", whoosh(0.45, up=False), S7 + 0.05, 0.035)
for i, notes in enumerate([[84, 88], [81, 86], [83, 88], [79, 84], [86, 91]]):
    for j, m in enumerate(notes):
        put("sfx", bell(m, 0.9), S7 + 0.8 + i * 0.75 + j * 0.08, 0.06, 0.3)
put("sfx", alert_tone(82), S7 + 0.8 + 5 * 0.75, 0.14)  # Unknown person
# riser into the word montage
k = ts(1.2)
put("sfx", onepole(noise(1.2), 300 + 6000 * (k / 1.2) ** 2) * (k / 1.2) ** 2 * 2, S8 - 1.2, 0.35)

# --- S8 word montage: one hit per word, climbing
for i, ch in enumerate([F, G, Am, Bb, C]):
    t = S8 + i * 0.82
    put("drums", kick(1.0), t, 1.0)
    put("drums", hat(1.0, True), t, 0.25)
    put("sfx", thud(0.6), t, 0.4)
    for j, m in enumerate(ch):
        put("music", piano(m + 12, 1.0), t + j * 0.01, 0.16)
    put("music", bass(ch[0] - 24, 0.8), t, 0.5)
put("music", bell(91, 1.6), S8 + 3.4, 0.06)

# --- S9 privacy: calm, no drums; one soft chord per line
put("music", pad([53, 60, 64, 69], S10 - S9 + 0.4, 0.25), S9, 0.5)
for t_, ch in ((0.3, [65, 69, 72]), (1.2, [64, 67, 72]), (2.1, [62, 65, 69, 74])):
    for j, m in enumerate(ch):
        put("music", piano(m, 2.4), S9 + t_ + j * 0.02, 0.17)
    put("sfx", thud(0.35), S9 + t_, 0.35)

# --- S10 outro: everything resolves on C
impact(S10 + 0.15, [36, 48, 55, 64, 67, 72])
put("music", pad([48, 55, 64, 67, 72], DUR - S10, 0.3), S10 + 0.15, 0.6)
for i, m in enumerate([72, 76, 79, 84, 88]):
    put("music", bell(m, 2.5), S10 + 0.8 + i * 0.09, 0.045, -0.4 + 0.2 * i)
put("music", bell(96, 2.5), S10 + 1.4, 0.03)

# --- a whoosh for every wipe, never the same twice
for i, w in enumerate(WIPES):
    d = RNG.uniform(0.55, 0.75)
    # soft and darker: the wipe should be felt, not heard over the music
    top = RNG.uniform(900, 1300)
    put(
        "sfx",
        whoosh(d, up=i % 2 == 0, top=top),
        w - d / 2,
        RNG.uniform(0.035, 0.045),
        RNG.uniform(-0.4, 0.4),
    )


# ---------------------------------------------------------------- mix
def reverb(x: np.ndarray, seconds: float, mix: float, seed: int) -> np.ndarray:
    k = ts(seconds)
    out = np.empty_like(x)
    size = 1 << int(np.ceil(np.log2(len(x) + len(k))))
    for c in range(2):
        ir = noise(seconds, seed + c) * np.exp(-k * 6.9 / seconds)
        ir = np.convolve(ir, np.ones(8) / 8, mode="same")  # darker tail
        wet = np.fft.irfft(np.fft.rfft(x[:, c], size) * np.fft.rfft(ir, size), size)[: len(x)]
        out[:, c] = x[:, c] + mix * wet * np.std(x[:, c]) / (np.std(wet) + 1e-12)
    return out


music = reverb(BUS["music"], 2.2, 0.35, 1)
sfx = reverb(BUS["sfx"], 1.2, 0.18, 3)
drums_ = reverb(BUS["drums"], 0.8, 0.12, 5)
mix = music + drums_ + sfx
t = np.arange(N) / SR
mix *= (np.minimum(1, t / 0.4) * np.minimum(1, np.maximum(0, (DUR - t) / 2.5)))[:, None]
mix = np.tanh(mix / np.max(np.abs(mix)) * 1.6) / np.tanh(1.6) * 0.89  # gentle glue
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes())
