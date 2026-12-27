"""DroidCam / webcam capture at the device's full rate, independent of tracking."""

from collections import deque
import ctypes
from ipaddress import ip_address
import json
import os
from pathlib import Path
import sys
from threading import Event, Lock, Thread
from time import monotonic
from urllib.request import urlopen
from zlib import crc32

import cv2
from cv2_enumerate_cameras import enumerate_cameras
import numpy as np


FRAME_RATE = 60
HISTORY = 14


def raise_priority(level):
    """Let the calling thread run before the model threads when all cores are busy."""
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentThread.restype = ctypes.c_void_p
        kernel.SetThreadPriority(ctypes.c_void_p(kernel.GetCurrentThread()), level)


def cameras():
    return list(enumerate_cameras(cv2.CAP_DSHOW))


def find_camera(index):
    available = cameras()
    if index is None:
        device = next((cam for cam in available if "droidcam" in cam.name.lower()), None)
    else:
        device = next((cam for cam in available if cam.index == index), None)
    if device is None:
        detected = ", ".join(f"{cam.index}: {cam.name}" for cam in available) or "yok"
        raise RuntimeError(f"Kamera bulunamadı. Windows kameraları: {detected}")
    return device


class PhoneStream:
    """The phone's own video, without the DroidCam program in between.

    That program decodes, redraws and rescales every picture, which costs a slow
    computer one or two processor cores. The phone serves one viewer at a time.
    """

    def __init__(self, url):
        self.response = urlopen(url, timeout=3)
        if "multipart" not in self.response.headers.get("Content-Type", ""):
            self.response.close()
            raise ConnectionError("Telefon başka bir programa bağlı.")

    def read(self):
        try:
            return self.next_picture()
        except (OSError, ValueError):        # the phone went to sleep or left the network
            return False, None

    def next_picture(self):
        length = None
        while True:
            line = self.response.readline(512)
            if not line:
                return False, None
            if line.lower().startswith(b"content-length:"):
                length = int(line.split(b":")[1])
            elif line in (b"\r\n", b"\n") and length:
                break
        if not 0 < length < 8_000_000:
            return False, None
        data = self.response.read(length)
        if len(data) < length:
            return False, None
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return frame is not None, frame

    def release(self):
        self.response.close()


def known_phone(small=False):
    """Address of the phone last used in the DroidCam program, from its settings.

    Free DroidCam writes its name on HD video only, so `small` asks for clean 480p.
    """
    size = "640x480" if small else "1280x720"
    folder = Path(os.environ.get("APPDATA", "")) / "droidcam-obs-client" / "basic" / "scenes"
    for file in sorted(folder.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            sources = json.loads(file.read_text(encoding="utf-8")).get("sources", [])
        except (OSError, ValueError):
            continue
        for source in sources:
            settings = source.get("settings", {})
            address = settings.get("wifi_ip") or settings.get("cur_dev_ip")
            if source.get("id") == "droidcam_obs" and address and ip_address(address).is_private:
                return f"http://{address}:{int(settings.get('app_port') or 4747)}/video?{size}"
    return None


def open_phone(small=False):
    try:
        url = known_phone(small)
        return PhoneStream(url) if url else None
    except (OSError, ValueError):            # asleep, elsewhere, or busy with the DroidCam program
        return None


def open_source(args):
    if args.stream:
        try:
            return PhoneStream(args.stream), "Telefon (doğrudan)"
        except (OSError, ValueError):
            pass
        capture = cv2.VideoCapture(args.stream, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
        ])
        if capture.isOpened():
            return capture, "Video akışı"
        capture.release()
        raise RuntimeError("Video akışı açılamadı. DroidCam adresini kontrol et.")

    if args.camera is None and (phone := open_phone(getattr(args, "small", False))):
        return phone, "Telefon (doğrudan)"
    device = find_camera(args.camera)
    # The two Windows camera backends assign different device numbers.
    matches = [cam for cam in enumerate_cameras(cv2.CAP_MSMF) if cam.name == device.name]
    candidates = [*matches, device] if len(matches) == 1 else [device]
    for camera in candidates:
        capture = cv2.VideoCapture(camera.index, camera.backend)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            # Without an explicit request Windows opens the device at 30 FPS.
            capture.set(cv2.CAP_PROP_FPS, FRAME_RATE)
            return capture, device.name
        capture.release()
    raise RuntimeError("Telefonda DroidCam’i aç, sonra tekrar dene.")


def fit_frame(frame, limit):
    height, width = frame.shape[:2]
    if max(width, height) <= limit:
        return frame
    scale = limit / max(width, height)
    return cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_LINEAR)


class Camera:
    """Keep a short history so the picture can be shown in step with its landmarks."""

    def __init__(self, args):
        self.args = args
        self.guard = Lock()
        self.stop = Event()
        self.frames = deque(maxlen=HISTORY)
        self.source = ""
        self.error = None
        self.rate = 0.0
        self.thread = None
        self.listener = None

    def start(self):
        if self.args.image:
            frame = cv2.imdecode(np.fromfile(self.args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"Görsel okunamadı: {self.args.image}")
            self.source = "Örnek görüntü"
            self.keep(monotonic(), fit_frame(frame, 1280))
            return
        self.thread = Thread(target=self.read, name="DroidCam", daemon=True)
        self.thread.start()

    def read(self):
        raise_priority(1)
        try:
            capture, source = open_source(self.args)
            try:
                dark_since = None
                signature = None
                counted, since = 0, monotonic()
                while not self.stop.is_set():
                    ok, frame = capture.read()
                    now = monotonic()
                    if not ok:
                        raise RuntimeError("Kamera bağlantısı kesildi. Telefondaki DroidCam’i kontrol et.")
                    if now - since >= 1:
                        self.rate = counted / (now - since)
                        counted, since = 0, now
                    # The virtual device supplies black frames until the phone is connected.
                    if frame[::16, ::16].mean() < 6:
                        if dark_since is None:
                            dark_since = now
                        if now - dark_since > 4:
                            raise RuntimeError("Görüntü siyah. Telefonda DroidCam’i aç ve ışığı kontrol et, sonra tekrar dene.")
                        continue
                    dark_since = None
                    # It also repeats the last picture when the phone is slower.
                    checksum = crc32(frame[::12].tobytes())
                    if checksum == signature:
                        continue
                    signature = checksum
                    counted += 1
                    self.source = source
                    self.keep(now, fit_frame(frame, 1280))
            finally:
                capture.release()
        except Exception as error:
            self.error = error

    def keep(self, moment, frame):
        with self.guard:
            self.frames.append((moment, frame))
        if self.listener:
            self.listener(moment, frame)

    def at(self, moment):
        """The newest frame taken no later than `moment`, or the oldest one kept."""
        with self.guard:
            if not self.frames:
                return None
            for item in reversed(self.frames):
                if item[0] <= moment:
                    return item
            return self.frames[0]

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=1.0)
