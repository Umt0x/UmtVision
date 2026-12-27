import argparse
from pathlib import Path
import sys
from time import monotonic, sleep

import cv2

from camera import Camera, cameras


def save_frame(args):
    """Track one frame, draw it without a window and write it to a file."""
    import moderngl
    import numpy as np

    from effects import Effects
    from renderer import Renderer
    from tracking import Tracker

    layers = {"face", "hands", "head", "eyes", "lips", "body", "stones", "beam", "portal", "sparks"}
    camera = Camera(args)
    tracker = Tracker(camera)
    camera.start()
    tracker.start()
    try:
        deadline = monotonic() + 40
        while not all(worker.ready.is_set() for worker in tracker.workers):
            if tracker.error():
                raise RuntimeError(tracker.error())
            if monotonic() > deadline:
                raise RuntimeError("Kameradan görüntü gelmiyor. DroidCam’i kontrol et.")
            sleep(0.02)
        moment, frame = camera.at(monotonic())
        hands, face, pose = (worker.at(moment) for worker in tracker.workers)
    finally:
        tracker.close()
    size = frame.shape[1::-1]
    effects = Effects()
    for step in range(40):
        canvas = effects.update(moment + step / 60, 1 / 60, hands, face, (), layers, size)
    scene = dict(layers=layers, portal=effects.portal, canvas=canvas, face=face, hands=hands, pose=pose, time=moment,
                 mirror=not args.image, bone_mix=.94, snap=(-1.0, (0, 0), (0.0, 1.0)))
    pixels = Renderer(moderngl.create_context(standalone=True, require=330)).snapshot(frame, moment, scene)
    ok, data = cv2.imencode(args.output.suffix or ".png", np.ascontiguousarray(pixels[:, :, ::-1]))
    if not ok:
        raise RuntimeError(f"Görsel yazılamadı: {args.output}")
    data.tofile(args.output)
    print(f"Yuz: {int(face is not None)} | El: {len(hands)} | Vucut: {int(pose is not None)}")


def main():
    parser = argparse.ArgumentParser(description="UmtVision kamera takibi")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--camera", type=int, help="Kamera numarasını elle seç")
    inputs.add_argument("--stream", help="DroidCam HTTP video adresini kullan")
    inputs.add_argument("--image", type=Path, help="Tek bir görsel ile dene")
    inputs.add_argument("--list-cameras", action="store_true", help="Windows kameralarını listele")
    parser.add_argument("--output", type=Path, help="İlk işlenmiş kamera karesini PNG olarak yaz")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    # Hand the interpreter over quickly so that tracking never holds up a drawn frame.
    sys.setswitchinterval(0.001)
    try:
        if args.list_cameras:
            for camera in cameras():
                print(f"{camera.index}: {camera.name}")
        elif args.output:
            save_frame(args)
        else:
            from window import run

            app, window = run(args)
            app.exec()
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"UmtVision: {error}\n")
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
