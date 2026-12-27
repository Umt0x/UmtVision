"""The UmtVision window: live view, switches on the left and measurements on the right."""

import ctypes
from datetime import datetime
from pathlib import Path
import sys
from threading import Thread
from time import monotonic

import cv2
import moderngl
from PyQt6.QtCore import QRectF, QStandardPaths, Qt, QTimer
from PyQt6.QtGui import QIcon, QKeySequence, QPainter, QPixmap, QShortcut, QSurfaceFormat
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QSlider, QStackedWidget, QVBoxLayout, QWidget)

from audio import Audio
from camera import Camera, raise_priority
from effects import PATTERNS, Effects
from nowplaying import NowPlaying
from powers import POWERS
from renderer import Renderer
from snap import flash
from tracking import Tracker
from widgets import ACCENT, BG, MUTED, PANEL, WHITE, Control, DataPanel, glyph


ROWS = (
    ("face", "Yüz hatları", "1"), ("hands", "El kemikleri", "2"), ("head", "Baş yönü", "3"), ("eyes", "Gözler", "4"),
    ("lips", "Dudaklar", "5"), ("body", "Vücut iskeleti", "6"), ("skull", "Kafatası", "7"),
)
EFFECTS = (("portal", "El karesi", "8"), ("beam", "Göz ışını", "9"), ("stones", "Sonsuzluk taşları", "0"),
           ("sparks", "El enerjisi", "E"), ("song", "Şarkı sözü", "J"))
LAYERS = frozenset(name for name, _, _ in ROWS + EFFECTS) - {"skull"}

STYLE = f"""
QWidget {{ background: {BG}; color: {WHITE}; font-family: "Segoe UI"; font-size: 14px; }}
QWidget#panel {{ background: {PANEL}; border-radius: 12px; }}
QWidget#panel QLabel {{ background: transparent; }}
QLabel#title {{ font-family: "Segoe UI Semibold"; font-size: 15px; }}
QLabel#muted {{ color: {MUTED}; font-size: 13px; }}
QLabel#big {{ font-family: "Segoe UI Semibold"; font-size: 21px; }}
QLabel#toast {{ background: #2b3323; color: {ACCENT}; border-radius: 9px; padding: 8px 14px; }}
QToolTip {{ background: #292a2c; color: {WHITE}; border: 1px solid #47494c; padding: 4px; }}
QSlider::groove:horizontal {{ height: 4px; background: #47494c; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {WHITE}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::handle:horizontal:focus {{ background: {ACCENT}; }}
"""


def label(text, name=""):
    result = QLabel(text)
    result.setObjectName(name)
    return result


class View(QOpenGLWidget):
    """Draws at the monitor's rate; tracking results are picked up as they arrive."""

    def __init__(self, window):
        super().__init__(window)
        self.window_ = window
        self.renderer = None
        self.last = monotonic()
        self.painted = self.last
        self.count = 0
        self.save_to = self.frozen = None
        self.moment, self.marks, self.revision = None, ([], None, None), 0
        self.pause = QTimer(self, singleShot=True, timeout=self.step)
        self.pause.setTimerType(Qt.TimerType.PreciseTimer)
        self.frameSwapped.connect(self.again)

    def again(self):
        if self.window_.session and self.window_.playing:
            if self.window_.light:
                # The panel's repaints also land here, so keep a single pending frame.
                if not self.pause.isActive():
                    self.pause.start(max(0, round(30 - (monotonic() - self.painted) * 1000)))
            else:
                self.step()

    def step(self):
        """Refresh the panel together with the picture: a separate repaint costs a whole frame."""
        if monotonic() - self.window_.ticked > .062:
            self.window_.tick()
        self.update()

    def initializeGL(self):
        self.renderer = Renderer(moderngl.create_context(require=330))

    def paintGL(self):
        window = self.window_
        session = window.session
        if session is None or self.renderer is None:
            return
        now = monotonic()
        dt = min(now - self.last, .1)
        self.last = self.painted = now
        item = session.camera.at(now - session.tracker.delay())
        if item is None:
            return
        moment, frame = item
        tracker, effects = session.tracker, window.effects
        size = frame.shape[1::-1]
        # Landmarks belong to a picture; keep them until the next one. A still photo has
        # only one picture, so there the results themselves mark the change.
        key = moment if not window.args.image else tuple(id(worker.latest) for worker in tracker.workers)
        if key != self.moment:
            self.moment = key
            self.revision += 1
            self.marks = tracker.hands.at(moment), tracker.face.at(moment), tracker.pose.at(moment)
        hands, face, pose = self.marks
        while tracker.hands.snaps:
            center = tracker.hands.snaps.pop(0)
            if "stones" in window.layers:
                effects.snap(now, center, size)
        step = dt * (1.1 if window.hidden else -1.6)
        window.vanish = min(1.0, max(0.0, window.vanish + step))
        # Anything drawn on the body would give the invisible person away.
        layers = window.layers & {"song"} if window.vanish > .4 else window.layers
        canvas = effects.update(now, dt, hands, face, tracker.hands.armed, layers, size)
        tracker.pose.enabled = effects.wants_pose(window.layers, hands)
        tracker.sync()
        age = effects.snap_age(now)
        powers = effects.powers
        # The time stone holds the picture still while everything drawn on it keeps moving.
        if powers.active == 5:
            self.frozen = self.frozen or (moment, frame)
            moment, frame = self.frozen
        else:
            self.frozen = None
        scene = dict(revision=self.revision, power=(*map(float, powers.center), float(powers.active), powers.level),
                     layers=layers, plate=window.plate, vanish=window.vanish, portal=effects.portal, canvas=canvas, face=face, hands=hands, pose=pose,
                     time=now, mirror=window.mirror, bone_mix=.94, snap=(age, effects.snap_center, flash(age)),
                     radius=0 if window.isFullScreen() else 12 * self.devicePixelRatioF())
        ctx = self.renderer.ctx
        if self.save_to:
            path, self.save_to = self.save_to, None
            pixels = self.renderer.snapshot(frame, moment, scene)
            Thread(target=write_photo, args=(path, pixels), daemon=True).start()
        ratio = self.devicePixelRatioF()
        view = (max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio)))
        target = ctx.detect_framebuffer(self.defaultFramebufferObject())
        self.renderer.render(target, view, frame, moment, scene)
        window.seen = (face, effects.looking, effects.gestures)
        self.count += 1


def write_photo(path, pixels):
    ok, data = cv2.imencode(".png", pixels[:, :, ::-1])
    if ok:
        path.parent.mkdir(parents=True, exist_ok=True)
        data.tofile(path)


class Session:
    """One camera connection with its trackers."""

    def __init__(self, args):
        self.camera = Camera(args)
        self.tracker = Tracker(self.camera)
        self.camera.start()
        self.tracker.start()


class CameraWindow(QWidget):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.layers = LAYERS
        self.mirror = not args.image
        self.playing = self.light = False
        self.session = None
        self.hidden, self.vanish, self.plate, self.capture_at = False, 0.0, None, 0.0
        self.effects = Effects()
        self.audio = Audio(self)
        self.other = NowPlaying()
        self.other.start()
        self.seen = (None, "—", [])
        self.stat_at, self.fps, self.still = monotonic(), 0.0, 0

        self.setWindowTitle("UmtVision")
        self.setWindowIcon(QIcon(self.brand_icon(48)))
        area = QApplication.primaryScreen().availableGeometry()
        self.setMinimumSize(1080, 815)
        self.resize(min(1560, area.width() - 60), min(860, area.height() - 60))
        self.build()
        self.keys()
        self.ticked = 0.0
        self.timer = QTimer(self, interval=66, timeout=self.idle_tick)
        self.timer.start()

    # ------------------------------------------------------------ layout
    @staticmethod
    def brand_icon(size):
        image = QPixmap(size, size)
        image.fill(Qt.GlobalColor.transparent)
        p = QPainter(image)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        glyph(p, "brand", QRectF(1, 1, size - 2, size - 2), ACCENT, 1.5)
        p.end()
        return image

    def build(self):
        page = QVBoxLayout(self)
        page.setContentsMargins(18, 14, 18, 14)
        page.setSpacing(12)
        self.page = page

        self.header = QWidget()
        row = QHBoxLayout(self.header)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        mark = QLabel()
        mark.setPixmap(self.brand_icon(30))
        row.addWidget(mark)
        row.addSpacing(2)
        row.addWidget(label("UmtVision", "big"))
        row.addSpacing(14)
        self.status = label("", "muted")
        row.addWidget(self.status)
        row.addStretch()
        self.sound = Control("", "sound", "U")
        self.sound.setToolTip("Sesi kapat veya aç (U)")
        self.sound.setAccessibleName("Ses")
        self.sound.clicked.connect(self.toggle_sound)
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(80)
        self.volume.setFixedWidth(84)
        self.volume.setAccessibleName("Ses düzeyi")
        self.volume.valueChanged.connect(self.set_volume)
        row.addWidget(self.sound)
        row.addWidget(self.volume)
        row.addSpacing(8)
        self.head_buttons = {}
        for name, text, symbol, key, action, sticky in (
                ("photo", "Fotoğraf", "photo", "P", self.photo, False), ("light", "Hafif mod", "light", "L", self.toggle_light, True),
                ("mirror", "Ayna", "mirror", "M", self.toggle_mirror, True), ("panel", "Veriler", "panel", "V", self.toggle_panel, True),
                ("full", "Tam ekran", "full", "F", self.toggle_fullscreen, False)):
            button = Control(text, symbol, key)
            button.setCheckable(sticky)
            button.clicked.connect(action)
            self.head_buttons[name] = button
            row.addWidget(button)
        self.head_buttons["mirror"].setChecked(self.mirror)
        self.head_buttons["panel"].setChecked(True)
        self.head_buttons["light"].setToolTip("Bilgisayarı daha az yorar: 30 FPS ve daha seyrek takip (L)")
        page.addWidget(self.header)

        middle = QHBoxLayout()
        middle.setSpacing(12)
        page.addLayout(middle, 1)
        middle.addWidget(self.build_switches())

        center = QVBoxLayout()
        center.setSpacing(10)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.build_message())
        self.view = View(self)
        self.stack.addWidget(self.view)
        center.addWidget(self.stack, 1)
        center.addWidget(self.build_patterns())
        middle.addLayout(center, 1)

        self.data = DataPanel()
        middle.addWidget(self.data)
        self.toast = label("", "toast")
        self.toast.setParent(self)
        self.toast.hide()

    def build_switches(self):
        self.sidebar = QWidget(objectName="panel")
        self.sidebar.setFixedWidth(236)
        column = QVBoxLayout(self.sidebar)
        column.setContentsMargins(10, 12, 10, 12)
        column.setSpacing(1)
        self.switches = {}
        for title, rows in (("Takip", ROWS), ("Efektler", EFFECTS)):
            heading = label(title, "title")
            heading.setContentsMargins(10, 6 if title == "Takip" else 14, 0, 5)
            column.addWidget(heading)
            for name, text, key in rows:
                switch = Control(text, name, key, "switch")
                switch.setChecked(name in self.layers)
                switch.clicked.connect(lambda _, name=name: self.toggle(name))
                self.switches[name] = switch
                column.addWidget(switch)
        self.pin = Control("Kareyi sabitle", "pin", "K", "switch")
        self.pin.setToolTip("El karesini ekranda olduğu yerde tut (K)")
        self.pin.clicked.connect(self.toggle_pin)
        column.addWidget(self.pin)
        self.cloak = Control("Görünmezlik", "cloak", "G", "switch")
        self.cloak.setToolTip("Kaybol veya görün (G). H: boş odayı yeniden çek")
        self.cloak.clicked.connect(self.toggle_hidden)
        column.addWidget(self.cloak)
        self.clean = Control("Yazısız görüntü", "clean", "Y", "switch")
        self.clean.setToolTip("DroidCam yazısı olmayan 480p görüntü iste (Y)")
        self.clean.setVisible(not self.args.image)
        self.clean.clicked.connect(self.toggle_clean)
        column.addSpacing(8)
        column.addWidget(self.clean)
        column.addStretch()
        self.hint = label("Başparmağınla orta parmağını\nbirleştir, sonra şıklat.", "muted")
        self.hint.setContentsMargins(10, 8, 0, 8)
        column.addWidget(self.hint)
        self.snap_button = Control("Şıklatmayı dene", "snap", "S")
        self.snap_button.setSizePolicy(self.switches["face"].sizePolicy())
        self.snap_button.clicked.connect(self.preview_snap)
        column.addWidget(self.snap_button)
        return self.sidebar

    def build_message(self):
        box = QWidget()
        column = QVBoxLayout(box)
        column.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message = label("", "big")
        self.detail = label("", "muted")
        self.detail.setWordWrap(True)
        self.detail.setFixedWidth(400)
        for item in (self.message, self.detail):
            item.setAlignment(Qt.AlignmentFlag.AlignCenter)
            column.addWidget(item, alignment=Qt.AlignmentFlag.AlignCenter)
        self.retry = Control("Tekrar dene")
        self.retry.clicked.connect(self.connect_camera)
        column.addSpacing(10)
        column.addWidget(self.retry, alignment=Qt.AlignmentFlag.AlignCenter)
        return box

    def build_patterns(self):
        self.patterns = QWidget()
        row = QHBoxLayout(self.patterns)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.chips = []
        for index, name in enumerate(PATTERNS):
            chip = Control(name, kind="chip")
            chip.setToolTip(f"El karesinin içinde {name.lower()} göster")
            chip.clicked.connect(lambda _, index=index: self.effects.set_pattern(index))
            self.chips.append(chip)
            row.addWidget(chip)
        row.addStretch()
        self.speed = label("", "muted")
        row.addWidget(self.speed)
        return self.patterns

    def keys(self):
        actions = [(key, lambda name=name: self.toggle(name)) for name, _, key in ROWS + EFFECTS]
        actions += [("S", self.preview_snap), ("N", lambda: self.effects.next_pattern()), ("P", self.photo), ("L", self.toggle_light),
                    ("M", self.toggle_mirror), ("V", self.toggle_panel), ("Y", self.toggle_clean), ("K", self.toggle_pin), ("G", self.toggle_hidden), ("H", self.capture_room), ("F", self.toggle_fullscreen), ("U", self.toggle_sound),
                    ("Q", self.close), ("Esc", self.escape)]
        for key, action in actions:
            QShortcut(QKeySequence(key), self, activated=action)

    # ------------------------------------------------------------ actions
    def toggle(self, name):
        self.layers = self.layers ^ {name}
        self.switches[name].set_look(checked=name in self.layers)
        self.audio.play("tick")

    def toggle_mirror(self):
        self.mirror = not self.mirror
        self.head_buttons["mirror"].set_look(checked=self.mirror)

    def toggle_panel(self):
        shown = self.data.isHidden()
        self.data.setVisible(shown)
        self.head_buttons["panel"].set_look(checked=shown)

    def toggle_hidden(self):
        if self.playing and self.plate is None:
            self.capture_room()
        else:
            self.hidden = self.playing and not self.hidden
        self.cloak.set_look(checked=self.hidden)
        if self.playing and self.plate is not None:
            self.audio.play("open" if self.hidden else "close")

    def capture_room(self):
        """Count down so that the person can leave, then keep a picture of the empty room."""
        if self.playing and not self.capture_at:
            self.hidden, self.plate = False, None
            self.capture_at = monotonic() + 6

    def count_down(self, now):
        left = self.capture_at - now
        if left > 0:
            text = f"Kadrajdan tamamen çık: {left:.0f}"
            if self.toast.text() != text:
                self.notify(text)
                self.audio.play("tick")
            return
        self.capture_at = 0.0
        self.plate = self.session.camera.at(now)[1].copy()
        self.audio.play("shutter")
        self.notify("Oda çekildi. Geri gel, G ile kaybol.")

    def toggle_pin(self):
        if not self.playing:
            self.pin.set_look(checked=False)
            return
        if "portal" not in self.layers:
            self.toggle("portal")
        self.effects.toggle_pin(self.session.camera.at(monotonic())[1].shape[1::-1])

    def toggle_clean(self):
        """Free DroidCam marks HD video only; 480p comes without its text."""
        if self.args.image:
            return
        self.args.small = not getattr(self.args, "small", False)
        self.clean.set_look(checked=self.args.small)
        self.connect_camera()

    def toggle_light(self):
        self.light = not self.light
        self.head_buttons["light"].set_look(checked=self.light)
        if self.session:
            self.session.tracker.set_light(self.light)
        self.notify("Hafif mod açık: 30 FPS, daha az yük" if self.light else "Hafif mod kapalı")

    def toggle_sound(self):
        self.audio.muted = not self.audio.muted
        self.sound.set_look("mute" if self.audio.muted else "sound")

    def set_volume(self, value):
        self.audio.volume = value / 100
        self.audio.muted = False
        self.sound.set_look("sound" if value else "mute")

    def toggle_fullscreen(self):
        full = not self.isFullScreen()
        for widget in (self.header, self.sidebar, self.patterns):
            widget.setVisible(not full)
        self.page.setContentsMargins(*((0, 0, 0, 0) if full else (18, 14, 18, 14)))
        self.showFullScreen() if full else self.showNormal()

    def escape(self):
        self.toggle_fullscreen() if self.isFullScreen() else self.close()

    def preview_snap(self):
        if self.playing:
            item = self.session.camera.at(monotonic())
            self.effects.snap(monotonic(), None, item[1].shape[1::-1])

    def photo(self):
        if self.playing:
            folder = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)) / "UmtVision"
            self.view.save_to = folder / f"UmtVision-{datetime.now():%Y%m%d-%H%M%S}.png"
            self.audio.play("shutter")
            self.notify(f"Fotoğraf kaydedildi: {folder}")

    def notify(self, text):
        self.toast.setText(text)
        self.toast.adjustSize()
        spot = self.stack.geometry()
        self.toast.move(spot.center().x() - self.toast.width() // 2, spot.top() + 16)
        self.toast.show()
        self.toast.raise_()
        QTimer.singleShot(2600, lambda: self.toast.text() == text and self.toast.hide())

    # ------------------------------------------------------------ session
    def connect_camera(self):
        self.disconnect_camera()
        self.effects = Effects()
        self.say("Görsel yükleniyor…" if self.args.image else "Kamera açılıyor…")
        self.status.setText("Takip hazırlanıyor…")
        try:
            self.session = Session(self.args)
            self.session.tracker.set_light(self.light)
        except (OSError, RuntimeError, cv2.error) as error:
            self.fail(str(error))

    def disconnect_camera(self):
        self.playing = False
        self.hidden, self.vanish, self.plate, self.capture_at = False, 0.0, None, 0.0
        self.audio.play_song(self.effects.song.audio, False)
        session, self.session = self.session, None
        if session:
            session.tracker.close()

    def say(self, title, detail="", retry=False):
        self.message.setText(title)
        self.detail.setText(detail)
        self.retry.setVisible(retry)
        self.stack.setCurrentIndex(0)

    def fail(self, detail):
        self.disconnect_camera()
        self.seen = (None, "—", [])
        self.status.setText("Bağlantı bekleniyor")
        self.speed.setText("")
        self.audio.follow({})
        self.audio.play_song(self.effects.song.audio, False)
        self.say("Görüntü alınamadı", detail, True)

    def idle_tick(self):
        """Keeps things moving while no picture is being drawn."""
        if not self.playing or monotonic() - self.ticked > .25:
            self.tick()

    def tick(self):
        """Fifteen times a second: errors, sounds, measurements and hints."""
        self.ticked = monotonic()
        session = self.session
        if session is None:
            return
        error = session.tracker.error()
        if error:
            self.fail(str(error))
            return
        if not self.playing:
            if session.camera.frames:
                self.playing = True
                self.stack.setCurrentIndex(1)
                self.status.setText("")
                self.view.last = monotonic()
                self.view.update()
                if getattr(self.args, "small", False) and session.camera.frames[-1][1].shape[1] > 700:
                    self.notify("480p gelmedi: bilgisayardaki DroidCam programını kapat, telefon doğrudan bağlansın.")
            return
        if self.view.isVisible() and monotonic() - self.view.painted > .3:
            self.view.update()
        effects, tracker = self.effects, session.tracker
        if self.capture_at:
            self.count_down(monotonic())
        for cue in effects.cues:
            self.audio.play(cue)
        effects.cues.clear()
        self.audio.follow(effects.loops if self.view.isVisible() and not self.isMinimized() else {})
        song = effects.song
        other = self.other
        other.wanted = song.playing
        if other.track and (other.playing or song.audio is None):
            song.follow(other.track, other.text)
            song.position = other.position()
            self.audio.play_song(song.audio, False)
        else:
            song.follow(None, None)
            song.position = self.audio.play_song(song.audio, song.playing and not self.isMinimized())

        need = self.layers
        tracker.hands.enabled = bool(need & {"hands", "stones", "portal", "sparks", "song"})
        tracker.face.enabled = bool(need & {"face", "head", "eyes", "lips", "skull", "beam", "portal"}) or self.data.isVisible()

        now = monotonic()
        if now - self.stat_at >= 1:
            self.fps = self.view.count / (now - self.stat_at)
            self.view.count, self.stat_at = 0, now
            loading = not all(w.ready.is_set() for w in tracker.workers)
            self.still = 0 if self.args.image or session.camera.rate else self.still + 1
            if loading:
                self.status.setText("Takip modelleri yükleniyor…")
            elif self.still > 3:
                self.status.setText("Görüntü donuk: telefondaki DroidCam’i kontrol et.")
            else:
                self.status.setText(session.camera.source)
            camera = "" if self.args.image else f"   ·   Kamera {session.camera.rate:.0f}"
            self.speed.setText(f"Ekran {self.fps:.0f} FPS{camera}")
        if self.pin.isChecked() != effects.portal.pinned:
            self.pin.set_look(checked=effects.portal.pinned)
        for index, chip in enumerate(self.chips):
            if chip.isChecked() != (index == effects.portal.pattern):
                chip.set_look(checked=index == effects.portal.pattern)
        self.data.show_data(*self.seen, (self.fps, session.camera.rate, tracker.hands.rate, tracker.face.rate), self.mirror)
        if effects.snap_age(now) >= 0:
            hint = "Şıklattın!\n"
        elif "stones" not in self.layers:
            hint = "Şıklatma için sonsuzluk\ntaşlarını aç."
        elif tracker.hands.armed:
            hint = "Taşlar hazır.\nŞimdi şıklat!"
        elif "portal" in self.layers and not effects.portal.used:
            hint = "İki elinle kare yap:\nbaş ve işaret parmakların."
        else:
            hint = "Başparmağınla orta parmağını\nbirleştir, sonra şıklat."
        self.switches["stones"].setToolTip("Güçler (yarım sn tut):\n" + "\n".join(
            f"{name}: {how}" for name, _, how in POWERS.values()))
        if self.hint.text() != hint:
            self.hint.setText(hint)

    def closeEvent(self, event):
        self.timer.stop()
        self.other.halt.set()
        self.audio.stop()
        self.disconnect_camera()
        event.accept()


def run(args):
    surface = QSurfaceFormat()
    surface.setVersion(3, 3)
    surface.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    surface.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(surface)
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("UmtVision")
    app = QApplication(sys.argv[:1])
    raise_priority(2)
    app.setStyleSheet(STYLE)
    window = CameraWindow(args)
    if sys.platform == "win32":
        dark = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(int(window.winId()), 20, ctypes.byref(dark), ctypes.sizeof(dark))
    window.show()
    QTimer.singleShot(0, window.connect_camera)
    return app, window
