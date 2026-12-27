"""Short cues and soft loops, played by Qt outside the Python threads."""

from pathlib import Path

from PyQt6.QtCore import QUrl
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer, QSoundEffect


SOUNDS = Path(__file__).resolve().parent.parent / "assets" / "sounds"
CUES = ("snap", "open", "close", "next", "arm", "shutter", "tick")
LOOPS = ("portal", "beam", "charge", "arc")


class Audio:
    def __init__(self, parent):
        self.volume = 0.8
        self.muted = False
        self.cues = {name: self.load(name, parent) for name in CUES}
        self.loops = {name: self.load(name + "_loop", parent) for name in LOOPS}
        for effect in self.loops.values():
            effect.setLoopCount(QSoundEffect.Loop.Infinite.value)
            effect.setVolume(0)
        self.levels = dict.fromkeys(LOOPS, 0.0)
        self.parent = parent
        self.music = self.output = self.track = None

    def play_song(self, path, wanted):
        """Play or pause the user's own song; returns its position in seconds."""
        if path is None:
            return None
        if self.music is None or self.track != path:
            if not wanted:
                return None
            if self.music is None:
                self.music, self.output = QMediaPlayer(self.parent), QAudioOutput(self.parent)
                self.music.setAudioOutput(self.output)
                self.music.setLoops(QMediaPlayer.Loops.Infinite.value)
            self.track = path
            self.music.setSource(QUrl.fromLocalFile(str(path)))
        self.output.setVolume(0.0 if self.muted else self.volume)
        playing = self.music.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if wanted and not playing:
            self.music.play()
        elif not wanted and playing:
            self.music.pause()
        return self.music.position() / 1000

    @staticmethod
    def load(name, parent):
        effect = QSoundEffect(parent)
        effect.setSource(QUrl.fromLocalFile(str(SOUNDS / f"{name}.wav")))
        return effect

    def play(self, name):
        if self.muted or self.volume <= 0:
            return
        effect = self.cues[name]
        effect.setVolume(self.volume)
        effect.play()

    def follow(self, levels):
        """Fade the loops to the given loudness; silent ones are stopped."""
        for name, effect in self.loops.items():
            target = 0.0 if self.muted else levels.get(name, 0.0) * self.volume
            level = self.levels[name] + (target - self.levels[name]) * 0.35
            if level < 0.01 and target < 0.01:
                level = 0.0
            if level == self.levels[name]:
                continue
            self.levels[name] = level
            effect.setVolume(level)
            if level and not effect.isPlaying():
                effect.play()
            elif not level and effect.isPlaying():
                effect.stop()

    def stop(self):
        if self.music:
            self.music.stop()
        for effect in (*self.loops.values(), *self.cues.values()):
            effect.stop()
