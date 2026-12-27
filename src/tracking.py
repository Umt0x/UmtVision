"""Hands, face and pose tracking in a separate process.

Python threads share one interpreter lock, so models in the window's own process make
the picture stutter. Here the window only sends small frames through shared memory and
reads back the latest results. It asks for the landmarks at the moment of the frame it
is showing, and small gaps are bridged with the measured motion.
"""

import ctypes
import multiprocessing
import os
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import BoundedSemaphore, Condition, Event, Thread
from time import monotonic
from types import ModuleType
from urllib.request import urlopen
from zipfile import is_zipfile

import cv2
import numpy as np

from camera import fit_frame
from face_tracking import FaceTrack
from hand_tracking import HandSmoother
from snap import SnapDetector


MODELS = Path(__file__).resolve().parent.parent / "models"
MODEL_BASE = "https://storage.googleapis.com/mediapipe-models"
MAX_PREDICTION = 0.075
INPUT = 640                              # longest side of the frames the models see
HEADER = np.dtype([("moment", "f8"), ("size", "i4", 2), ("shape", "i4", 2)])
SHARED = HEADER.itemsize + INPUT * INPUT * 3


def model_path(name):
    path = MODELS / f"{name}.task"
    if path.is_file() and is_zipfile(path):
        return str(path)
    MODELS.mkdir(exist_ok=True)
    family = name.removesuffix("_lite")
    url = f"{MODEL_BASE}/{family}/{name}/float16/1/{name}.task"
    print(f"Model indiriliyor: {name}", flush=True)
    download = NamedTemporaryFile(dir=MODELS, suffix=".download", delete=False)
    temp = Path(download.name)
    try:
        with download, urlopen(url, timeout=30) as response:
            download.write(response.read())
        if not is_zipfile(temp):
            raise RuntimeError(f"{name} modeli indirilemedi. İnternet bağlantısını kontrol et.")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return str(path)


def options(name):
    from mediapipe.tasks.python import BaseOptions

    return BaseOptions(model_asset_path=model_path(name))


def vision():
    """The vision part of MediaPipe. It is slow to import and only the tracking process needs it."""
    # MediaPipe also imports a sound recorder that scans every audio device first. Only
    # pictures are used here, so an empty stand-in takes its place.
    sys.modules.setdefault("sounddevice", ModuleType("sounddevice"))
    from mediapipe.tasks.python import vision as module

    return module


def to_image(shot):
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=shot.image)


class Shot:
    """A small RGB frame, plus the size of the picture its landmarks belong to."""

    def __init__(self, moment, image, shape):
        self.moment, self.image, self.shape = moment, image, shape


class Inbox:
    """The tracking process's view of the camera: the newest frame in shared memory."""

    def __init__(self, memory, lock, fresh):
        self.memory, self.lock, self.fresh = memory, lock, fresh
        self.ready = Condition()
        self.shot = None
        Thread(target=self.read, name="Kareler", daemon=True).start()

    def read(self):
        while True:
            self.fresh.wait()
            self.fresh.clear()
            with self.lock:
                head = np.frombuffer(self.memory.buf, HEADER, 1)[0]
                (height, width), moment = head["size"], float(head["moment"])
                shape = tuple(int(v) for v in head["shape"])
                pixels = np.frombuffer(self.memory.buf, np.uint8, height * width * 3, HEADER.itemsize)
                image = pixels.reshape(height, width, 3).copy()
            with self.ready:
                self.shot = Shot(moment, image, shape)
                self.ready.notify_all()

    def newer(self, seen, timeout=0.25):
        with self.ready:
            self.ready.wait_for(lambda: self.shot and self.shot.moment > seen, timeout)
            return self.shot if self.shot and self.shot.moment > seen else None


# The camera software needs processor time too. Without it DroidCam drops its frames,
# so at most two models may run at the same moment.
TURNS = BoundedSemaphore(2)


class Worker(Thread):
    """Runs one model on the newest frame, at most `rate` times a second.

    The window holds an unstarted twin of each worker that receives its results.
    """

    def __init__(self, inbox, publish, name, rate, search):
        super().__init__(name=name, daemon=True)
        self.search = 1 / search         # looking for a missing hand or face can be slower
        self.inbox, self.publish = inbox, publish
        self.interval = self.normal = 1 / rate
        self.enabled = True
        self.halt = Event()
        self.latest = None
        self.error = None
        self.rate = 0.0
        self.latency = 0.05
        self.ready = Event()

    def run(self):
        try:
            self.open()
            seen, stamp = 0.0, 0
            counted, since = 0, monotonic()
            while not self.halt.is_set():
                now = monotonic()
                if now - since >= 1:
                    self.rate = counted / (now - since)
                    counted, since = 0, now
                if not self.enabled:
                    if self.latest is not None:
                        self.latest = None
                        self.reset()
                        self.publish(self)
                    elif not self.ready.is_set():
                        self.publish(self)
                    self.ready.set()
                    self.halt.wait(0.05)
                    continue
                shot = self.inbox.newer(seen)
                if shot is None:
                    continue
                start = monotonic()
                seen = shot.moment
                stamp = max(stamp + 1, int(seen * 1000))
                with TURNS:
                    self.latest = self.infer(shot, seen, stamp)
                self.ready.set()
                counted += 1
                done = monotonic()
                self.latency += 0.15 * (done - seen - self.latency)
                self.publish(self)
                pace = self.interval if self.found() else max(self.interval, self.search)
                self.halt.wait(max(0.004, pace - (done - start)))
        except Exception as error:
            self.error = str(error) or type(error).__name__
            self.publish(self)
        finally:
            self.close()

    def reset(self):
        pass

    def found(self):
        return self.latest is not None

    def extras(self):
        return {}

    def state(self):
        return dict(latest=self.latest, rate=self.rate, latency=self.latency, error=self.error, **self.extras())

    def receive(self, state):
        for name, value in state.items():
            setattr(self, name, value)
        self.ready.set()


class HandWorker(Worker):
    def __init__(self, inbox=None, publish=None):
        super().__init__(inbox, publish, "Eller", 18, 6)
        self.smoother = HandSmoother()
        self.detector = SnapDetector()
        self.snaps = []
        self.fired = None
        self.armed = ()
        self.scan_both_at = 0.0
        self.models = {}

    def open(self):
        VISION = vision()
        for count in (1, 2):
            self.models[count] = VISION.HandLandmarker.create_from_options(VISION.HandLandmarkerOptions(
                base_options=options("hand_landmarker"), running_mode=VISION.RunningMode.VIDEO, num_hands=count))

    def infer(self, shot, moment, stamp):
        # With num_hands=2 MediaPipe runs the palm detector continuously
        # for a single hand. Periodically check for the second hand.
        count = 2 if moment >= self.scan_both_at else 1
        result = self.models[count].detect_for_video(to_image(shot), stamp)
        self.smoother.update(result, stamp, shot.shape)
        tracks = self.smoother.visible_tracks
        if len(tracks) != 1:
            self.scan_both_at = 0.0
        elif count == 2:
            self.scan_both_at = moment + 0.45
        self.armed, fired = self.detector.update(tracks, stamp)
        self.fired = None if fired is None else fired.copy()
        return moment, [(t.id, t.label, t.filtered.copy(), t.velocity.copy()) for t in tracks]

    def found(self):
        return bool(self.latest and self.latest[1])

    def extras(self):
        return dict(armed=self.armed, fired=self.fired)

    def receive(self, state):
        super().receive(state)
        if self.fired is not None:
            self.snaps.append(self.fired)

    def at(self, moment):
        """[(id, label, 21x3 pixel landmarks)] moved to the given time."""
        if self.latest is None:
            return []
        stamp, hands = self.latest
        ahead = float(np.clip(moment - stamp, 0, MAX_PREDICTION))
        if moment - stamp > 0.4:
            return []
        out = []
        for key, label, points, velocity in hands:
            # Palm motion is reliable; finger motion is noisier, so trust it less.
            drift = velocity[[0, 5, 9, 13, 17]].mean(axis=0)
            step = (drift + (velocity - drift) * 0.55) * ahead
            step[:, 2] = 0
            out.append((key, label, points + step))
        return out

    def reset(self):
        self.smoother = HandSmoother()
        self.detector = SnapDetector()
        self.armed = ()

    def close(self):
        for model in self.models.values():
            model.close()


class FaceWorker(Worker):
    def __init__(self, inbox=None, publish=None):
        super().__init__(inbox, publish, "Yüz", 15, 4)
        self.track = FaceTrack()
        self.model = None

    def open(self):
        VISION = vision()
        self.model = VISION.FaceLandmarker.create_from_options(VISION.FaceLandmarkerOptions(
            base_options=options("face_landmarker"), running_mode=VISION.RunningMode.VIDEO,
            # The default 0.5 loses the face as soon as the head turns well to the side.
            min_face_detection_confidence=0.3, min_tracking_confidence=0.4, output_face_blendshapes=True))

    def infer(self, shot, moment, stamp):
        result = self.model.detect_for_video(to_image(shot), stamp)
        return self.track.update(result, moment, shot.shape)

    def at(self, moment):
        face = self.latest
        if face is None or moment - face.moment > 0.5:
            return None
        ahead = float(np.clip(moment - face.moment, 0, MAX_PREDICTION))
        return face.moved(ahead)

    def reset(self):
        self.track = FaceTrack()

    def close(self):
        if self.model:
            self.model.close()


class PoseWorker(Worker):
    def __init__(self, inbox=None, publish=None):
        super().__init__(inbox, publish, "Vücut", 5, 2)
        self.model = None
        self.previous = None

    def open(self):
        VISION = vision()
        self.model = VISION.PoseLandmarker.create_from_options(VISION.PoseLandmarkerOptions(
            base_options=options("pose_landmarker_lite"), running_mode=VISION.RunningMode.VIDEO, num_poses=1))

    def infer(self, shot, moment, stamp):
        result = self.model.detect_for_video(to_image(shot), stamp)
        if not result.pose_landmarks:
            self.previous = None
            return None
        height, width = shot.shape[:2]
        marks = result.pose_landmarks[0]
        points = np.array([(p.x * width, p.y * height, p.z * width) for p in marks], np.float32)
        seen = np.array([min(1.0 if p.visibility is None else p.visibility,
                             1.0 if p.presence is None else p.presence) for p in marks], np.float32)
        velocity = np.zeros_like(points)
        if self.previous is not None:
            before, old, _, drift = self.previous
            elapsed = max(moment - before, 1e-3)
            if elapsed < 0.6:
                size = max(np.linalg.norm(points[11, :2] - points[12, :2]), width * 0.08)
                motion = np.linalg.norm(points[:, :2] - old[:, :2], axis=1, keepdims=True) / size
                # Hold still joints steady but let quick movement through.
                weight = np.clip(0.30 + motion * 5, 0.30, 0.92)
                measured = (points - old) / elapsed
                points = old + weight * (points - old)
                velocity = drift + 0.5 * (measured * weight - drift)
        self.previous = (moment, points, seen, velocity)
        return self.previous

    def at(self, moment):
        if self.latest is None:
            return None
        stamp, points, seen, velocity = self.latest
        if moment - stamp > 0.7:
            return None
        ahead = float(np.clip(moment - stamp, 0, 0.12))
        step = velocity * ahead
        step[:, 2] = 0
        return points + step, seen

    def reset(self):
        self.previous = None

    def close(self):
        if self.model:
            self.model.close()


def serve(name, lock, fresh, link):
    """Entry point of the tracking process."""
    cores = os.cpu_count() or 1
    if sys.platform == "win32" and 4 < cores <= 64:
        # Always leave two cores to the camera software and the window. A low priority
        # would do the opposite of what is wanted: on a busy PC it stops tracking entirely.
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.c_size_t((1 << cores) - 4))
    cv2.setNumThreads(1)
    vision()                             # import once here, not in three threads at the same time
    memory = SharedMemory(name)
    inbox = Inbox(memory, lock, fresh)
    sending = Condition()

    def publish(worker):
        with sending:
            try:
                link.send((worker.name, worker.state()))
            except OSError:
                pass

    workers = [kind(inbox, publish) for kind in (HandWorker, FaceWorker, PoseWorker)]
    for worker in workers:
        worker.start()
    try:
        while (settings := link.recv()) is not None:
            for worker, (enabled, interval) in zip(workers, settings):
                worker.enabled, worker.interval = enabled, interval
    except (EOFError, OSError):
        pass                             # the window is gone
    for worker in workers:
        worker.halt.set()
    for worker in workers:
        worker.join(timeout=1.0)


class Tracker:
    """The window's side: sends frames, keeps the latest results of the three workers."""

    def __init__(self, camera):
        self.camera = camera
        self.hands, self.face, self.pose = self.workers = (HandWorker(), FaceWorker(), PoseWorker())
        self.settings = None
        self.light = self.closing = False
        self.lost = None
        self.memory = SharedMemory(create=True, size=SHARED)
        context = multiprocessing.get_context("spawn")
        self.lock, self.fresh = context.Lock(), context.Event()
        self.link, other = context.Pipe()
        self.process = context.Process(target=serve, args=(self.memory.name, self.lock, self.fresh, other),
                                       name="UmtVision takip", daemon=True)
        self.process.start()
        other.close()
        camera.listener = self.send

    def start(self):
        Thread(target=self.receive, name="Sonuclar", daemon=True).start()
        self.sync()

    def send(self, moment, frame):
        """Called by the camera thread for every new picture."""
        if self.closing:
            return
        image = cv2.cvtColor(fit_frame(frame, INPUT), cv2.COLOR_BGR2RGB)
        with self.lock:
            head = np.frombuffer(self.memory.buf, HEADER, 1)
            head["moment"], head["size"], head["shape"] = moment, image.shape[:2], frame.shape[:2]
            np.frombuffer(self.memory.buf, np.uint8, image.size, HEADER.itemsize)[:] = image.ravel()
        self.fresh.set()

    def receive(self):
        twins = {worker.name: worker for worker in self.workers}
        try:
            while True:
                name, state = self.link.recv()
                twins[name].receive(state)
        except (EOFError, OSError):
            if not self.closing:
                self.lost = "Takip işlemi beklenmedik şekilde kapandı. Tekrar dene."

    def sync(self):
        """Pass on which models are needed, only when that changes."""
        settings = tuple((worker.enabled, worker.normal * (2 if self.light else 1)) for worker in self.workers)
        if settings != self.settings and not self.closing:
            self.settings = settings
            try:
                self.link.send(settings)
            except OSError:
                pass

    def set_light(self, light):
        """Fewer inferences a second for a cooler, quieter computer."""
        self.light = light
        self.sync()

    def error(self):
        return self.camera.error or self.lost or next((w.error for w in self.workers if w.error), None)

    def delay(self):
        """Show the picture slightly late so that overlays sit on it exactly."""
        if self.camera.args.image:
            return 0.0
        active = [w.latency for w in (self.hands, self.face) if w.enabled and w.latest]
        return min(max(active, default=0.0), 0.085)

    def close(self):
        self.closing = True
        self.camera.close()
        try:
            self.link.send(None)
        except OSError:
            pass
        self.process.join(timeout=2.0)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.0)
        self.link.close()
        try:
            self.memory.close()
            self.memory.unlink()
        except BufferError:
            pass                         # a last view is still alive; the system frees it on exit
