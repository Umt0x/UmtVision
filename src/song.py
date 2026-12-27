"""Lyrics that rise from a flat hand. Words and music come from the user's own files in sarki/."""

from pathlib import Path
import re

import numpy as np


FOLDER = Path(__file__).resolve().parent.parent / "sarki"
AUDIO = (".mp3", ".m4a", ".wav", ".ogg", ".flac")
STAMP = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")
SECONDS_PER_LINE = 2.6                 # for plain text without [mm:ss] stamps
RISE = 4.0                             # how long a line stays in the air


def load_lines(text):
    """[(second, line)] from .lrc stamps, or evenly spaced plain lines."""
    timed, plain = [], []
    for raw in text.splitlines():
        stamps = STAMP.findall(raw)
        words = STAMP.sub("", raw).strip()
        if not words or (words.startswith("[") and words.endswith("]")):
            continue
        plain.append(words)
        timed += [(int(m) * 60 + float(s), words) for m, s in stamps]
    if timed:
        return sorted(timed), True
    return [(i * SECONDS_PER_LINE, line) for i, line in enumerate(plain)], False


def find_files():
    files = sorted(FOLDER.glob("*")) if FOLDER.is_dir() else []
    audio = next((f for f in files if f.suffix.lower() in AUDIO), None)
    words = next((f for f in files if f.suffix.lower() == ".lrc"), None) \
        or next((f for f in files if f.suffix.lower() == ".txt"), None)
    return audio, words


def flat(points, up):
    """A hand held sideways and open, as if something rested on it."""
    axis = points[9, :2] - points[0, :2]
    return up[1:].sum() >= 3 and abs(axis[1]) < abs(axis[0]) * .62


class Song:
    def __init__(self):
        self.audio, words = find_files()
        text = words.read_text(encoding="utf-8-sig", errors="replace") if words else ""
        self.lines, self.timed = load_lines(text)
        self.own = self.lines, self.timed
        self.external = None            # (title, artist) of what another program plays
        self.note = ""
        self.playing = False
        self.position = None            # set by the window from the music player
        self.clock = 0.0
        self.held = self.lost = 0.0
        self.next = 0
        self.rising = []                # (born, line)
        self.anchor = np.zeros(2)

    def follow(self, track, text):
        """Switch to another program's song, or back to the user's own files."""
        lines = load_lines(text)[0] if text else None
        if track == self.external and (lines is None or lines == self.lines):
            return
        self.external, self.next, self.rising, self.clock = track, 0, [], 0.0
        if track is None:
            self.lines, self.timed = self.own
            self.note = ""
        else:
            self.lines, self.timed = lines or [], True
            self.note = "Sözler aranıyor…" if text is None else "" if lines else "Bu şarkının sözü bulunamadı"

    def update(self, now, dt, hand):
        """`hand` is the 21 x 3 flat hand, or None."""
        if hand is not None:
            self.held += dt
            self.lost = 0.0
            top = hand[:, :2].mean(axis=0)
            top[1] = hand[:, 1].min()
            self.anchor = top if not self.playing else self.anchor + (top - self.anchor) * min(1, dt * 14)
        else:
            self.lost += dt
            self.held = 0.0
        if self.held > .25:
            self.playing = True
        elif self.lost > .7:
            self.playing = False
        if self.playing and self.lines:
            self.clock = self.position if self.position is not None else self.clock + dt
            end = self.lines[-1][0] + SECONDS_PER_LINE * 2
            if self.clock > end or (self.next and self.clock < self.lines[self.next - 1][0] - 1):
                self.next = 0           # start again
                if self.position is None:
                    self.clock = 0.0
            while self.next < len(self.lines) and self.lines[self.next][0] <= self.clock:
                if self.clock - self.lines[self.next][0] < 1.5:      # joining late skips old lines
                    self.rising.append((now, self.lines[self.next][1]))
                self.next += 1
        self.rising = [item for item in self.rising if now - item[0] < RISE][-6:]
