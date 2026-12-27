"""What Spotify, YouTube or any other player is playing, and timed lyrics for it from lrclib.net.

Only the song's title, artist and length are sent, and only after a flat hand asks for lyrics.
"""

import asyncio
from datetime import datetime, timezone
import json
import re
from threading import Event, Thread
from time import monotonic
from urllib.parse import urlencode
from urllib.request import Request, urlopen


NOISE = re.compile(r"[\(\[][^\)\]]*(official|video|audio|lyric|klip|clip|hd|4k|remaster|visualizer|feat)[^\)\]]*[\)\]]"
                   r"|official (music )?video|\s\|.*$", re.IGNORECASE)


def clean(title, artist):
    """YouTube puts both in the title and the channel name in the artist."""
    title = NOISE.sub("", title).strip(" -–—")
    artist = re.sub(r"\s*-\s*Topic$|VEVO$", "", artist).strip()
    parts = re.split(r"\s+[-–—]\s+", title, maxsplit=1)
    if len(parts) == 2:
        artist, title = parts
    return title.strip(), artist.strip()


def search(title, artist, length):
    """LRC text of the best match, or an empty string."""
    for query in ({"track_name": title, "artist_name": artist}, {"q": f"{artist} {title}"}):
        request = Request("https://lrclib.net/api/search?" + urlencode(query), headers={"User-Agent": "UmtVision"})
        with urlopen(request, timeout=8) as response:
            found = [item for item in json.load(response) if item.get("syncedLyrics")]
        if length > 30:
            found = [item for item in found if abs((item.get("duration") or 0) - length) < 12] or found
        if found:
            return found[0]["syncedLyrics"]
    return ""


class NowPlaying(Thread):
    def __init__(self):
        super().__init__(name="Calan sarki", daemon=True)
        self.wanted = False                # set while lyrics are on screen
        self.halt = Event()
        self.track = None                  # (title, artist)
        self.text = None                   # None: not looked up yet, "": nothing found
        self.playing = False
        self.anchor = (0.0, 0.0)           # (position, monotonic time it was true)
        self.length = 0.0

    def position(self):
        position, when = self.anchor
        return position + (monotonic() - when if self.playing else 0.0)

    def run(self):
        try:
            asyncio.run(self.watch())
        except Exception:                  # no media support: own files in sarki/ still work
            self.track = None

    async def watch(self):
        from winrt.windows.media.control import GlobalSystemMediaTransportControlsSessionManager as Manager

        manager = await Manager.request_async()
        looked_up = None
        while not self.halt.is_set():
            try:
                session = manager.get_current_session()
                if session is None:
                    self.track, self.playing = None, False
                else:
                    info = await session.try_get_media_properties_async()
                    timeline = session.get_timeline_properties()
                    playing = session.get_playback_info().playback_status == 4
                    position = timeline.position.total_seconds()
                    if playing:            # players report the position only now and then
                        age = (datetime.now(timezone.utc) - timeline.last_updated_time).total_seconds()
                        if 0 < age < 3600:
                            position += age
                    track = clean(info.title, info.artist) if info.title else None
                    if track != self.track:
                        self.text, looked_up = None, None
                    self.track, self.playing = track, playing
                    self.anchor = (position, monotonic())
                    self.length = timeline.end_time.total_seconds()
                if self.wanted and self.track and looked_up != self.track:
                    looked_up = self.track
                    try:
                        self.text = await asyncio.to_thread(search, *self.track, self.length)
                    except (OSError, ValueError):
                        self.text = ""
            except OSError:
                self.track, self.playing = None, False
            await asyncio.sleep(1.0)
