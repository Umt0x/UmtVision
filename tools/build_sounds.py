"""Synthesize assets/sounds/*.wav. Run only after changing a sound."""

from pathlib import Path
import wave

import numpy as np


OUT = Path(__file__).resolve().parent.parent / "assets" / "sounds"
RATE = 44100
random = np.random.default_rng(11)


def clock(seconds):
    return np.arange(int(RATE * seconds)) / RATE


def band(signal, low, high):
    """Soft circular band-pass, so that filtered loops stay seamless."""
    spectrum = np.fft.rfft(signal)
    f = np.maximum(np.fft.rfftfreq(len(signal), 1 / RATE), 1)
    return np.fft.irfft(spectrum / (1 + (low / f) ** 4) / (1 + (f / high) ** 4), len(signal))


def noise(seconds, low, high):
    wide = band(random.normal(0, 1, int(RATE * seconds)), low, high)
    return wide / np.abs(wide).max()


def sweep(t, start, end, bend=1.0):
    x = (t / t[-1]) ** bend
    return np.sin(2 * np.pi * np.cumsum(start * (end / start) ** x) / RATE)


def bell(t, frequency, decay):
    tone = sum(a * np.sin(2 * np.pi * frequency * m * t) * np.exp(-t * decay * (1 + .55 * i))
               for i, (m, a) in enumerate(((1, 1), (2.01, .45), (3.02, .22), (4.2, .12))))
    return tone * np.minimum(1, t * 400)


def place(track, sound, at):
    start = int(at * RATE)
    end = min(len(track), start + len(sound))
    track[start:end] += sound[:end - start]


def room(signal, wet=.3, seconds=1.1):
    """A small stereo reverb from decaying noise."""
    t = clock(seconds)
    out = []
    for _ in range(2):
        tail = random.normal(0, 1, len(t)) * np.exp(-t * 6 / seconds)
        n = len(signal) + len(tail)
        echo = np.fft.irfft(np.fft.rfft(signal, n) * np.fft.rfft(tail, n), n)[:len(signal)]
        out.append(signal + wet * echo / max(np.abs(echo).max(), 1e-9) * np.abs(signal).max())
    return np.stack(out, -1)


def save(name, signal, level=.8, fade=True):
    if signal.ndim == 1:
        signal = np.stack((signal, signal), -1)
    signal = signal / np.abs(signal).max() * level
    if fade:
        edge = np.minimum(1, np.arange(len(signal))[::-1] / (RATE * .05))
        signal = signal * edge[:, None]
    with wave.open(str(OUT / f"{name}.wav"), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((signal * 32767).astype("<i2").tobytes())


def snap():
    track = np.zeros(int(RATE * 3.0))
    t = clock(.09)
    click = noise(.09, 1400, 5200) * np.exp(-t * 95) + .7 * np.sin(2 * np.pi * 1850 * t) * np.exp(-t * 120)
    place(track, click * 1.5, 0)
    t = clock(1.5)
    place(track, sweep(t, 92, 30, .5) * np.exp(-t * 2.7) * np.minimum(1, t * 60) * 1.15, .03)
    t = clock(1.1)
    place(track, noise(1.1, 500, 7500) * np.exp(-t * 3.6) * np.minimum(1, t * 14) * .42, .03)
    # Small bells as the picture gathers itself again.
    for i, note in enumerate((523.25, 659.25, 783.99, 1046.5, 1318.5, 1568, 2093)):
        place(track, bell(clock(1.0), note, 5) * .14, 1.05 + i * .14)
    t = clock(1.3)
    place(track, noise(1.3, 2500, 9000) * np.sin(np.pi * t / 1.3) ** 2 * .10, 1.0)
    return room(track, .34, 1.4)


def opening():
    t = clock(.75)
    air = noise(.75, 350, 5200) * np.sin(np.pi * np.minimum(1, t / .42)) ** 1.5 * .5
    rise = sweep(t, 190, 920, .7) * np.exp(-((t - .20) / .13) ** 2) * .30
    track = air + rise
    place(track, bell(clock(.55), 880, 7) * .34, .18)
    place(track, bell(clock(.45), 1318.5, 7) * .28, .26)
    return room(track, .30)


def closing():
    t = clock(.5)
    air = noise(.5, 250, 3600) * np.exp(-((t - .10) / .09) ** 2) * .5
    track = air + sweep(t, 820, 150, .6) * np.exp(-t * 9) * np.minimum(1, t * 90) * .45
    return room(track, .22)


def change():
    t = clock(.22)
    return room(bell(t, 1174.7, 20) * .6 + noise(.22, 2500, 8000) * np.exp(-t * 90) * .5, .15, .4)


def arm():
    track = np.zeros(int(RATE * 1.1))
    for i, note in enumerate((293.66, 369.99, 440, 554.37, 659.25, 880)):
        place(track, bell(clock(.8), note, 5.5) * (.35 + .05 * i), i * .065)
    t = clock(1.1)
    return room(track + sweep(t, 55, 110) * np.sin(np.pi * t / 1.1) * .35, .32)


def shutter():
    t = clock(.2)
    track = noise(.2, 1500, 9000) * np.exp(-t * 120)
    place(track, noise(.12, 900, 6000) * np.exp(-clock(.12) * 80) * .8, .075)
    return track


def tick():
    t = clock(.05)
    return np.sin(2 * np.pi * 1500 * t) * np.exp(-t * 130) * np.minimum(1, t * 900)


# Loops last two seconds and use whole numbers of cycles, so the ends meet.
def chord(t, notes, wobble):
    left = sum(a * np.sin(2 * np.pi * f * t + i) for i, (f, a) in enumerate(notes))
    right = sum(a * np.sin(2 * np.pi * (f + .5) * t + i * 2) for i, (f, a) in enumerate(notes))
    swell = 1 + .25 * np.sin(2 * np.pi * wobble * t)
    return np.stack((left * swell, right * swell), -1)


def portal_loop():
    t = clock(2)
    pad = chord(t, ((110, .8), (165, .5), (220, .35), (330, .16)), 1)
    return pad + noise(2, 500, 2600)[:, None] * .22


def beam_loop():
    t = clock(2)
    saw = sum(np.sin(2 * np.pi * 88 * k * t) / k for k in range(1, 22))
    saw = band(saw * (1 + .35 * np.sin(2 * np.pi * 23 * t)), 60, 1500)
    return saw / np.abs(saw).max() + noise(2, 1800, 6500) * .20 * (1 + .5 * np.sin(2 * np.pi * 11 * t))


def charge_loop():
    t = clock(2)
    return chord(t, ((73.5, .9), (147, .5), (220.5, .35), (441, .16), (882, .07)), 6) + noise(2, 1800, 7000)[:, None] * .06


def arc_loop():
    n = int(RATE * 2)
    gate = np.zeros(n)
    for start in random.integers(0, n, 85):
        length = random.integers(120, 1500)
        gate[(start + np.arange(length)) % n] += np.exp(-np.arange(length) / length * 4) * random.uniform(.2, 1)
    t = clock(2)
    return noise(2, 1200, 9500) * np.minimum(gate, 1.2) + .16 * np.sin(2 * np.pi * 50 * t) * (1 + np.sin(2 * np.pi * 100 * t))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, sound, level in (("snap", snap(), .92), ("open", opening(), .6), ("close", closing(), .5), ("next", change(), .4),
                               ("arm", arm(), .55), ("shutter", shutter(), .5), ("tick", tick(), .18)):
        save(name, sound, level)
    for name, sound in (("portal", portal_loop()), ("beam", beam_loop()), ("charge", charge_loop()), ("arc", arc_loop())):
        save(name + "_loop", sound, .5, fade=False)
    for file in sorted(OUT.glob("*.wav")):
        with wave.open(str(file)) as f:
            data = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(float) / 32768
        jump = abs(data[0] - data[-2]) if "loop" in file.name else 0
        print(f"{file.name:18s} {len(data) / 2 / RATE:.2f} sn  tepe {np.abs(data).max():.2f}  rms {data.std():.3f}  dongu farki {jump:.3f}")
