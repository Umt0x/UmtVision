"""Painted controls and the live data panel of the UmtVision window."""

from collections import deque
from functools import lru_cache

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QAbstractButton, QSizePolicy, QWidget

from face_tracking import INNER_LIP, OUTER_LIP


BG, PANEL, RAISED, LINE = "#121212", "#1b1c1d", "#292a2c", "#3a3c3e"
WHITE, MUTED, ACCENT = "#f6f6f4", "#a7aaad", "#c6ee98"
ROSE, ICE, RED = "#ff7d93", "#86d8ff", "#ff6a5c"
HAND = Qt.CursorShape.PointingHandCursor


@lru_cache(maxsize=None)
def font(size, bold=False):
    result = QFont("Segoe UI Semibold" if bold else "Segoe UI")
    result.setPixelSize(size)
    return result


def glyph(p, name, box, color, width=1.7):
    """Line icons on a 24-unit grid."""
    p.save()
    p.translate(box.topLeft())
    p.scale(box.width() / 24, box.height() / 24)
    pen = QPen(QColor(color), width * 24 / box.width() * (box.width() / 24) ** .3)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    def line(*v):
        path = QPainterPath(QPointF(v[0], v[1]))
        for i in range(2, len(v), 2):
            path.lineTo(v[i], v[i + 1])
        p.drawPath(path)

    def ring(x, y, r, solid=False):
        if solid:
            p.setBrush(QColor(color))
        p.drawEllipse(QPointF(x, y), r, r)
        p.setBrush(Qt.BrushStyle.NoBrush)

    if name in ("full", "brand", "portal"):
        for x, dx in ((3, 1), (21, -1)):
            for y, dy in ((3, 1), (21, -1)):
                line(x, y + dy * 5, x, y, x + dx * 5, y)
        if name == "brand":
            ring(12, 12, 6)
            ring(12, 12, 2, True)
        elif name == "portal":
            line(8, 8, 16, 8, 16, 16, 8, 16, 8, 8)
    elif name == "mirror":
        line(12, 2, 12, 22)
        line(8, 6, 3, 17, 8, 17, 8, 6)
        line(16, 6, 21, 17, 16, 17, 16, 6)
    elif name == "eyes":
        path = QPainterPath(QPointF(2, 12))
        path.quadTo(12, 1.5, 22, 12)
        path.quadTo(12, 22.5, 2, 12)
        p.drawPath(path)
        ring(12, 12, 3.2)
    elif name == "face":
        p.drawEllipse(QRectF(4, 2, 16, 20))
        line(8.5, 9, 8.5, 10.5)
        line(15.5, 9, 15.5, 10.5)
        line(9, 15.5, 12, 16.7, 15, 15.5)
    elif name == "lips":
        line(2, 12, 8.5, 7.5, 12, 9, 15.5, 7.5, 22, 12, 16, 17, 8, 17, 2, 12, 9, 12.2, 15, 12.2, 22, 12)
    elif name == "hands":
        line(8, 20, 3, 12.5, 4.2, 11, 7, 13.5, 7, 6, 9, 5.4, 10, 11, 10, 3.6, 12.2, 3.6, 12.4, 11, 13.6, 4.8,
             15.5, 5.2, 15.5, 12, 17, 8, 18.8, 8.6, 18.6, 15, 16.5, 20.5, 8, 20.5)
    elif name == "head":
        p.drawEllipse(QRectF(6.5, 3, 11, 14))
        p.drawArc(QRectF(1.5, 6, 21, 7), 180 * 16, 180 * 16)
        line(9.5, 17, 9.5, 21)
        line(14.5, 17, 14.5, 21)
    elif name == "body":
        ring(12, 3.6, 2.2)
        line(3, 8, 12, 9.3, 21, 8)
        line(12, 9.3, 12, 15, 8, 22)
        line(12, 15, 16, 22)
        line(9, 12, 15, 12)
    elif name == "skull":
        path = QPainterPath(QPointF(7.5, 16.5))
        path.cubicTo(1, 13, 3, 2.5, 12, 2.5)
        path.cubicTo(21, 2.5, 23, 13, 16.5, 16.5)
        path.lineTo(16.5, 20.5)
        path.lineTo(7.5, 20.5)
        path.closeSubpath()
        p.drawPath(path)
        ring(8.8, 11, 1.7, True)
        ring(15.2, 11, 1.7, True)
        line(10.5, 18, 10.5, 20.5)
        line(13.5, 18, 13.5, 20.5)
    elif name == "stones":
        line(7, 4, 17, 4, 21, 9.5, 12, 21, 3, 9.5, 7, 4)
        line(3, 9.5, 21, 9.5)
        line(7, 4, 9, 9.5, 12, 21, 15, 9.5, 17, 4)
    elif name == "beam":
        ring(5, 12, 2.6)
        line(10, 12, 22, 12)
        line(12, 8, 20, 4)
        line(12, 16, 20, 20)
    elif name == "sparks":
        line(13, 2, 5, 13.5, 11.5, 13.5, 10, 22, 19, 10, 12.5, 10, 13, 2)
    elif name == "photo":
        p.drawRoundedRect(QRectF(2.5, 6.5, 19, 13.5), 3, 3)
        line(8, 6.5, 9.5, 4, 14.5, 4, 16, 6.5)
        ring(12, 13, 3.8)
    elif name in ("sound", "mute"):
        line(3, 9.5, 7, 9.5, 12, 5, 12, 19, 7, 14.5, 3, 14.5, 3, 9.5)
        if name == "sound":
            p.drawArc(QRectF(11, 8.5, 6, 7), -70 * 16, 140 * 16)
            p.drawArc(QRectF(11, 5, 10, 14), -60 * 16, 120 * 16)
        else:
            line(16, 9.5, 21, 14.5)
            line(21, 9.5, 16, 14.5)
    elif name == "light":
        path = QPainterPath(QPointF(5, 19))
        path.cubicTo(3, 9, 10, 4, 20, 4)
        path.cubicTo(20, 14, 15, 21, 5, 19)
        p.drawPath(path)
        line(5, 19, 13, 11)
    elif name == "panel":
        p.drawRoundedRect(QRectF(3, 4, 18, 16), 2.5, 2.5)
        line(14.5, 4, 14.5, 20)
    elif name == "song":
        ring(7, 18, 3, True)
        ring(17, 16, 3, True)
        line(10, 18, 10, 6, 20, 4, 20, 16)
    elif name == "cloak":
        path = QPainterPath(QPointF(5, 21))
        path.cubicTo(5, -2, 19, -2, 19, 21)
        path.lineTo(15.5, 18.5)
        path.lineTo(12, 21)
        path.lineTo(8.5, 18.5)
        path.closeSubpath()
        p.drawPath(path)
        ring(9.5, 10, 1.2, True)
        ring(14.5, 10, 1.2, True)
    elif name == "pin":
        line(8, 3, 16, 3)
        line(9.5, 3, 9.5, 10, 6, 14, 18, 14, 14.5, 10, 14.5, 3)
        line(12, 14, 12, 22)
    elif name == "clean":
        line(6, 8, 6, 5, 18, 5, 18, 8)
        line(12, 5, 12, 19)
        line(9.5, 19, 14.5, 19)
        line(3, 21, 21, 3)
    elif name == "snap":
        ring(12, 12, 3, True)
        for x, y in ((0, -1), (0, 1), (1, 0), (-1, 0), (.7, .7), (-.7, .7), (.7, -.7), (-.7, -.7)):
            line(12 + x * 6.5, 12 + y * 6.5, 12 + x * 9.5, 12 + y * 9.5)
    p.restore()


class Control(QAbstractButton):
    """A flat button; `kind` is 'button', 'switch' or 'chip'."""

    def __init__(self, text, symbol="", shortcut="", kind="button", parent=None):
        super().__init__(parent)
        self.setText(text)
        self.symbol, self.shortcut, self.kind = symbol, shortcut, kind
        self.setCheckable(kind != "button")
        self.setCursor(HAND)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setToolTip(f"{text} ({shortcut})" if shortcut else text)
        grow = QSizePolicy.Policy.Expanding if kind == "switch" else QSizePolicy.Policy.Fixed
        self.setSizePolicy(grow, QSizePolicy.Policy.Fixed)

    def sizeHint(self):
        if self.kind == "switch":
            return QSize(214, 35)
        width = self.fontMetrics().horizontalAdvance(self.text()) * 1.12
        if self.kind == "chip":
            return QSize(round(width) + 30, 32)
        return QSize(round(width) + (52 if self.symbol else 28) + (24 if self.shortcut else 0) if self.text() else 38, 36)

    def set_look(self, symbol=None, checked=None):
        if symbol is not None:
            self.symbol = symbol
        if checked is not None:
            self.setChecked(checked)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        on, over = self.isChecked(), self.underMouse() or self.isDown()
        w, h = self.width(), self.height()
        body = QRectF(.75, .75, w - 1.5, h - 1.5)
        fill = {"switch": PANEL, "chip": ACCENT if on else RAISED}.get(self.kind, "#34402a" if on else RAISED)
        if over and not (self.kind == "chip" and on):
            fill = "#333537"
        p.setPen(QPen(QColor(ACCENT), 1.5) if self.hasFocus() else Qt.PenStyle.NoPen)
        p.setBrush(QColor(fill))
        p.drawRoundedRect(body, 9 if self.kind != "chip" else h / 2, 9 if self.kind != "chip" else h / 2)
        ink = BG if self.kind == "chip" and on else WHITE if on or self.kind != "switch" else MUTED
        x = 11
        if self.symbol:
            size = 19
            left = (w - size) / 2 if not self.text() else x
            glyph(p, self.symbol, QRectF(left, (h - size) / 2, size, size), ACCENT if on else ink)
            x += size + 10
        p.setPen(QColor(ink))
        p.setFont(font(14 if self.kind != "chip" else 13, on and self.kind != "button"))
        if self.kind == "chip" or not (self.symbol or self.shortcut):
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text())
        else:
            p.drawText(QRectF(x, 0, w - x, h - 1), Qt.AlignmentFlag.AlignVCenter, self.text())
        right = w - 9
        if self.kind == "switch":
            track = QRectF(right - 32, h / 2 - 9, 32, 18)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(ACCENT if on else "#47494c"))
            p.drawRoundedRect(track, 9, 9)
            p.setBrush(QColor(BG if on else "#d6d6d6"))
            p.drawEllipse(QPointF(track.right() - 9 if on else track.left() + 9, h / 2), 6.2, 6.2)
            right -= 42
        if self.shortcut and self.kind != "chip" and self.text():
            p.setPen(QColor("#74777a"))
            p.setFont(font(12))
            p.drawText(QRectF(right - 24, 0, 22, h - 1), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, self.shortcut)


class DataPanel(QWidget):
    """Live measurements of the eyes, lips, head and hands."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(270)
        self.setMinimumHeight(560)
        self.face = None
        self.looking = "—"
        self.gestures = []
        self.rates = (0, 0, 0, 0)
        self.history = deque([0.0] * 90, maxlen=90)
        self.mirror = True

    def show_data(self, face, looking, gestures, rates, mirror):
        self.face, self.looking, self.gestures, self.rates, self.mirror = face, looking, gestures, rates, mirror
        self.history.append(face.data["open"] if face else 0.0)
        self.update()

    # ------------------------------------------------------------ drawing helpers
    def text(self, x, y, w, value, size=13, color=WHITE, bold=False, align=Qt.AlignmentFlag.AlignLeft):
        self.p.setPen(QColor(color))
        self.p.setFont(font(size, bold))
        self.p.drawText(QRectF(x, y, w, size * 1.7), align | Qt.AlignmentFlag.AlignVCenter, value)

    def card(self, y, height, title, state="", color=WHITE):
        p = self.p
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(PANEL))
        p.drawRoundedRect(QRectF(0, y, self.width(), height), 12, 12)
        self.text(15, y + 11, 110, title, 15, WHITE, True)
        self.text(105, y + 11, self.width() - 120, state, 14, color, True, Qt.AlignmentFlag.AlignRight)
        return y + 44

    def bar(self, y, name, value, color, label=None):
        p, x, w = self.p, 15, self.width() - 30
        self.text(x, y, 96, name, 13, MUTED)
        value = min(1.0, max(0.0, float(value)))
        track = QRectF(x + 90, y + 8, w - 90 - 46, 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(LINE))
        p.drawRoundedRect(track, 3, 3)
        if value > .01:
            p.setBrush(QColor(color))
            p.drawRoundedRect(QRectF(track.x(), track.y(), max(6, track.width() * value), 6), 3, 3)
        self.text(x + w - 42, y, 42, label or f"%{value * 100:.0f}", 13, WHITE, False, Qt.AlignmentFlag.AlignRight)
        return y + 24

    def paintEvent(self, _event):
        self.p = p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        d = self.face.data if self.face else None
        extra = max(0, min(26, (self.height() - 560) // 3))
        y = self.eyes(0, d, extra) + 10
        y = self.lips(y, d, extra) + 10
        y = self.head(y, d) + 10
        self.status(y)
        p.end()

    def eyes(self, top, d, extra):
        y = self.card(top, 150 + extra, "Göz", self.looking if d else "—", RED if d else MUTED)
        size = 88 + extra
        pad = QRectF(15, y, size, size)
        p = self.p
        p.setPen(QPen(QColor(LINE), 1.2))
        p.setBrush(QColor("#141516"))
        p.drawEllipse(pad)
        p.drawEllipse(pad.center(), size * .24, size * .24)
        p.drawLine(QPointF(pad.left(), pad.center().y()), QPointF(pad.right(), pad.center().y()))
        p.drawLine(QPointF(pad.center().x(), pad.top()), QPointF(pad.center().x(), pad.bottom()))
        if d:
            gx, gy = self.face.gaze[0] * (-1 if self.mirror else 1), self.face.gaze[1]
            reach = min(1.0, (gx * gx + gy * gy) ** .5 * 1.5)
            length = max((gx * gx + gy * gy) ** .5, 1e-6)
            spot = pad.center() + QPointF(gx / length * reach, gy / length * reach) * (size / 2 - 7)
            p.setPen(QPen(QColor(RED), 2))
            p.drawLine(pad.center(), spot)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(RED))
            p.drawEllipse(spot, 5.5, 5.5)
        x = 15 + size + 14
        # The person's own left eye is on the right of an unmirrored picture.
        rows = (("Sol göz", d and f"%{d['eye_left'] * 100:.0f}"), ("Sağ göz", d and f"%{d['eye_right'] * 100:.0f}"),
                ("Kırpma", d and str(d["blinks"])))
        for i, (name, value) in enumerate(rows):
            row = y + 6 + i * 27 + extra / 2
            self.text(x, row, 80, name, 13, MUTED)
            self.text(x, row, self.width() - x - 15, value or "—", 14, WHITE, True, Qt.AlignmentFlag.AlignRight)
        return top + 150 + extra

    def lips(self, top, d, extra):
        height = 236 + extra
        y = self.card(top, height, "Dudak", d["lips"] if d else "—", ROSE if d else MUTED)
        p = self.p
        box = QRectF(15, y, self.width() - 30, 58 + extra)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#141516"))
        p.drawRoundedRect(box, 8, 8)
        if d:
            # The real lip contour, straightened and centred.
            turn = self.face.rotation
            points = (self.face.points * (1, -1, -1) - self.face.origin) @ turn / self.face.scale
            middle = points[INNER_LIP, :2].mean(axis=0)
            scale = min(box.width() / 13, box.height() / 5.2)
            sign = -1 if self.mirror else 1
            for ring, color, width in ((OUTER_LIP, ROSE, 2), (INNER_LIP, WHITE, 1.4)):
                path = QPainterPath()
                for i, (px, py) in enumerate((points[ring, :2] - middle) * scale):
                    spot = QPointF(box.center().x() + sign * px, box.center().y() - py)
                    path.moveTo(spot) if i == 0 else path.lineTo(spot)
                path.closeSubpath()
                p.setPen(QPen(QColor(color), width))
                p.setBrush(QColor(255, 125, 147, 45) if ring is OUTER_LIP else QColor("#141516"))
                p.drawPath(path)
        y += box.height() + 6
        y = self.bar(y, "Açıklık", d["open"] if d else 0, ROSE, None if d else "—")
        y = self.bar(y, "Gülümseme", d["smile"] if d else 0, ROSE, None if d else "—")
        y = self.bar(y, "Genişlik", (d["width"] / 15.3) if d else 0, ROSE, None if d else "—")
        graph = QRectF(15, y + 4, self.width() - 30, 40)
        path = QPainterPath()
        for i, value in enumerate(self.history):
            spot = QPointF(graph.left() + graph.width() * i / 89, graph.bottom() - 2 - value * (graph.height() - 4))
            path.moveTo(spot) if i == 0 else path.lineTo(spot)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(LINE), 1))
        p.drawLine(graph.bottomLeft(), graph.bottomRight())
        p.setPen(QPen(QColor(ROSE), 1.8))
        p.drawPath(path)
        return top + height

    def head(self, top, d):
        y = self.card(top, 74, "Yüz", d["mood"] if d else "—", ICE if d else MUTED)
        if d:
            side = "sağa" if d["yaw"] < 0 else "sola"
            tilt = "yukarı" if d["pitch"] > 0 else "aşağı"
            words = f"{abs(d['yaw']):.0f}° {side}   {abs(d['pitch']):.0f}° {tilt}   {abs(d['roll']):.0f}° yatık"
        else:
            words = "Yüz bekleniyor"
        self.text(15, y - 4, self.width() - 30, words, 13, MUTED)
        return top + 74

    def status(self, top):
        hands = "  ·  ".join(self.gestures) or "—"
        y = self.card(top, 74, "El", hands, ACCENT if self.gestures else MUTED)
        screen, camera, hand, face = self.rates
        self.text(15, y - 4, self.width() - 30, f"Takip: el {hand:.0f}/sn, yüz {face:.0f}/sn", 13, MUTED)
