"""A single D435 reader. Keep pixels and their timestamps in one immutable sample."""

import math
from threading import Condition, Event, Thread
from time import monotonic_ns

from .hardware_config import camera_config


class D435:
    """Use the SDK directly for metadata missing from LeRobot 0.5.1 read_latest()."""

    def __init__(self, cfg):
        self.cfg = camera_config(cfg)
        self.changed = Condition()
        self.stop = Event()
        self.latest = self.error = self.last_id = None

    def __enter__(self):
        import pyrealsense2 as rs
        from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig

        c = RealSenseCameraConfig(
            **{k: v for k, v in self.cfg.items() if k not in {"type", "image_key"}}
        )
        config = rs.config()
        config.enable_device(c.serial_number_or_name)
        streams = [(rs.stream.color, rs.format.rgb8)]
        if c.use_depth:
            streams.append((rs.stream.depth, rs.format.z16))
        for kind, fmt in streams:
            config.enable_stream(kind, c.width, c.height, fmt, c.fps)
        self.pipe = rs.pipeline()
        active = self.pipe.start(config)
        try:
            device = active.get_device()
            if device.get_info(
                rs.camera_info.serial_number
            ) != c.serial_number_or_name or not device.get_info(rs.camera_info.name).endswith(" D435"):
                raise RuntimeError("unexpected RealSense device")
            for kind, fmt in streams:
                p = active.get_stream(kind).as_video_stream_profile()
                if (p.width(), p.height(), p.fps(), p.format()) != (c.width, c.height, c.fps, fmt):
                    raise RuntimeError("unsupported stream profile")
            self.thread = Thread(target=self._receive, daemon=True)
            self.thread.start()
            self.read(timeout=5)
            for _ in range(c.fps):
                self.read()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _receive(self):
        try:
            import numpy as np

            while not self.stop.is_set():
                frames = self.pipe.wait_for_frames(1000)
                arrival = monotonic_ns()
                color = frames.get_color_frame()
                rgb = np.asanyarray(color.get_data())
                if rgb.shape != (self.cfg["height"], self.cfg["width"], 3) or rgb.dtype != np.uint8:
                    raise RuntimeError("RGB8 shape or dtype changed")
                device_ms = color.get_timestamp()
                if not math.isfinite(device_ms) or device_ms < 0:
                    raise ValueError("invalid camera timestamp")
                sample = (
                    rgb.tobytes(),
                    color.get_frame_number(),
                    arrival,
                    device_ms,
                    str(color.get_frame_timestamp_domain()),
                )
                depth = None
                if self.cfg["use_depth"]:
                    depth = np.asanyarray(frames.get_depth_frame().get_data()).copy()
                with self.changed:
                    if self.latest:
                        previous = self.latest[0]
                        if (
                            sample[1] <= previous[1]
                            or sample[3] <= previous[3]
                            or sample[4] != previous[4]
                        ):
                            raise RuntimeError("duplicate or reversed D435 frame or clock change")
                    self.latest = (sample, depth)
                    self.changed.notify_all()
        except Exception as exc:
            with self.changed:
                self.error = exc
                self.changed.notify_all()

    def check_health(self):
        """Reject even a previously delivered sample once the reader reports failure."""
        with self.changed:
            if (
                self.stop.is_set()
                or self.error is not None
                or (hasattr(self, "thread") and not self.thread.is_alive())
            ):
                raise RuntimeError("D435 receiver stopped") from self.error

    def read(self, timeout=0.5):
        with self.changed:
            ready = self.changed.wait_for(
                lambda: self.stop.is_set()
                or self.error
                or (self.latest and self.latest[0][1] != self.last_id),
                timeout=timeout,
            )
            self.check_health()
            if not ready:
                raise TimeoutError("no new D435 frame")
            self.last_id = self.latest[0][1]
            return self.latest

    def __exit__(self, *_):
        with self.changed:
            self.stop.set()
            self.changed.notify_all()
        try:
            self.pipe.stop()
        finally:
            if hasattr(self, "thread") and self.thread.is_alive():
                self.thread.join(timeout=2)
                if self.thread.is_alive():
                    raise TimeoutError("D435 receiver did not terminate")


def _render(camera):
    from PIL import Image

    (pixels, number, stamp, ms, domain), depth = camera.read()
    w, h = camera.cfg["width"], camera.cfg["height"]
    rgb = Image.frombytes("RGB", (w, h), pixels)
    if depth is not None:
        pair = Image.new("RGB", (2 * w, h))
        pair.paste(rgb)
        pair.paste(Image.fromarray((depth >> 4).clip(0, 255).astype("uint8")), (w, 0))
        rgb = pair
    return rgb, f"D435 #{number} host_ns={stamp} camera_ms={ms} {domain}"


def preview(cfg, snapshot=None):
    """Use Tk with headless OpenCV installs or save one PNG without a display."""
    with D435(cfg) as camera:
        if snapshot is not None:
            image, title = _render(camera)
            with snapshot.open("xb") as out:
                image.save(out, "PNG")
            print(title)
            return
        import tkinter as tk
        from PIL import ImageTk

        root = tk.Tk()
        label = tk.Label(root)
        label.pack()
        closed = Event()
        root.protocol("WM_DELETE_WINDOW", closed.set)
        root.bind("<Escape>", lambda _: closed.set())
        try:
            while not closed.is_set():
                image, title = _render(camera)
                picture = ImageTk.PhotoImage(image)
                root.title(title)
                label.configure(image=picture)
                root.update()
        finally:
            root.destroy()
