import platform
import time
from collections import deque
from pathlib import Path
import cv2
import numpy as np


def _open_capture(device_id: int) -> cv2.VideoCapture:

    if platform.system() == "Windows":
        cap = cv2.VideoCapture(device_id, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(device_id)


class StereoCamera:


    def __init__(
        self,
        mode: str = "side_by_side",
        stereo_id: int = 0,
        left_id: int = 0,
        right_id: int = 1,
        width: int = 1280,
        height: int = 480,
        swap_lr: bool = False,
        fps: float = 30.0,
    ):
        self.mode = mode.lower()
        self.stereo_id = stereo_id
        self.left_id = left_id
        self.right_id = right_id
        self.width = width
        self.height = height
        self.swap_lr = swap_lr
        self.fps = fps

        self.cap_stereo = None
        self.cap_left = None
        self.cap_right = None
        self._opened = False

    def open(self) -> bool:
        if self.mode == "side_by_side":
            self.cap_stereo = _open_capture(self.stereo_id)
            if not self.cap_stereo.isOpened():
                return False
            self.cap_stereo.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap_stereo.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap_stereo.set(cv2.CAP_PROP_FPS, self.fps)
            self._opened = True
            return True

        elif self.mode == "dual":
            self.cap_left = _open_capture(self.left_id)
            self.cap_right = _open_capture(self.right_id)
            if not (self.cap_left.isOpened() and self.cap_right.isOpened()):
                self.release()
                return False
            mjpg = cv2.VideoWriter_fourcc(*"MJPG")
            for cap in (self.cap_left, self.cap_right):
                cap.set(cv2.CAP_PROP_FOURCC, mjpg)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
            self._opened = True
            return True

        else:
            raise ValueError(
                f"Mode kamera tidak dikenal: '{self.mode}'. Gunakan 'side_by_side' atau 'dual'."
            )

    def read(self):


        if not self._opened:
            return False, None, None

        if self.mode == "side_by_side":
            ret, frame = self.cap_stereo.read()
            if not ret or frame is None:
                return False, None, None
            mid = frame.shape[1] // 2
            left = frame[:, :mid].copy()
            right = frame[:, mid:].copy()
        else:
            ok_l = self.cap_left.grab()
            ok_r = self.cap_right.grab()
            if not (ok_l and ok_r):
                return False, None, None
            ret_l, left = self.cap_left.retrieve()
            ret_r, right = self.cap_right.retrieve()
            if not (ret_l and ret_r) or left is None or right is None:
                return False, None, None

            if (left.shape[1], left.shape[0]) != (self.width, self.height):
                left = cv2.resize(left, (self.width, self.height))
            if (right.shape[1], right.shape[0]) != (self.width, self.height):
                right = cv2.resize(right, (self.width, self.height))

        if self.swap_lr:
            left, right = right, left

        return True, left, right

    def get_frame_size(self):

        ret, left, _ = self.read()
        if ret and left is not None:
            return left.shape[1], left.shape[0]
        if self.mode == "side_by_side":
            return self.width // 2, self.height
        return self.width, self.height

    def release(self):
        for cap in (self.cap_stereo, self.cap_left, self.cap_right):
            if cap is not None:
                cap.release()
        self.cap_stereo = None
        self.cap_left = None
        self.cap_right = None
        self._opened = False

    def __enter__(self):
        if not self.open():
            raise RuntimeError(
                "Gagal membuka stereo camera. Jalankan `python 0_check_camera.py` "
                "untuk memeriksa ID dan mode kamera yang terhubung."
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class StereoVideoReader:


    def __init__(
        self,
        video_path: str | Path,
        right_video_path: str | Path | None = None,
        swap_lr: bool = False,
    ):
        self.video_path = str(video_path)
        self.right_video_path = str(right_video_path) if right_video_path else None
        self.swap_lr = swap_lr
        self.is_dual = self.right_video_path is not None

        self.cap_left = cv2.VideoCapture(self.video_path)
        if not self.cap_left.isOpened():
            raise FileNotFoundError(f"Tidak dapat membuka video: {self.video_path}")

        self.cap_right = None
        if self.is_dual:
            self.cap_right = cv2.VideoCapture(self.right_video_path)
            if not self.cap_right.isOpened():
                self.cap_left.release()
                raise FileNotFoundError(
                    f"Tidak dapat membuka video kanan: {self.right_video_path}"
                )

        raw_w = int(self.cap_left.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_h = int(self.cap_left.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.width = raw_w if self.is_dual else raw_w // 2
        self.height = raw_h
        fps = self.cap_left.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 30.0

        count_l = int(self.cap_left.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.is_dual:
            count_r = int(self.cap_right.get(cv2.CAP_PROP_FRAME_COUNT))
            self.frame_count = min(count_l, count_r)
        else:
            self.frame_count = count_l

    def read(self):
        if self.is_dual:
            ret_l, left = self.cap_left.read()
            ret_r, right = self.cap_right.read()
            if not (ret_l and ret_r) or left is None or right is None:
                return False, None, None
            if (left.shape[1], left.shape[0]) != (self.width, self.height):
                left = cv2.resize(left, (self.width, self.height))
            if (right.shape[1], right.shape[0]) != (self.width, self.height):
                right = cv2.resize(right, (self.width, self.height))
        else:
            ret, frame = self.cap_left.read()
            if not ret or frame is None:
                return False, None, None
            mid = frame.shape[1] // 2
            left = frame[:, :mid].copy()
            right = frame[:, mid:].copy()

        if self.swap_lr:
            left, right = right, left

        return True, left, right

    def seek(self, frame_idx: int):
        frame_idx = max(0, min(frame_idx, max(0, self.frame_count - 1)))
        self.cap_left.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        if self.is_dual and self.cap_right is not None:
            self.cap_right.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    def release(self):
        if self.cap_left is not None:
            self.cap_left.release()
        if self.cap_right is not None:
            self.cap_right.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


def add_camera_args(parser):

    import config

    parser.add_argument(
        "--mode",
        choices=["side_by_side", "dual"],
        default=config.CAMERA_MODE,
        help="Mode stereo camera: 'side_by_side' (1 USB) atau 'dual' (2 USB).",
    )
    parser.add_argument(
        "--stereo-id",
        type=int,
        default=config.STEREO_CAMERA_ID,
        help="Index device untuk mode side_by_side.",
    )
    parser.add_argument(
        "--left-id",
        type=int,
        default=config.CAMERA_LEFT_ID,
        help="Index device kamera kiri untuk mode dual.",
    )
    parser.add_argument(
        "--right-id",
        type=int,
        default=config.CAMERA_RIGHT_ID,
        help="Index device kamera kanan untuk mode dual.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Lebar frame (side_by_side: total lebar, dual: lebar per kamera).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Tinggi frame.",
    )
    parser.add_argument(
        "--swap",
        action="store_true",
        default=config.SWAP_LEFT_RIGHT,
        help="Tukar gambar kiri dan kanan jika terbalik.",
    )
    return parser


def create_camera_from_args(args) -> StereoCamera:

    import config

    if args.mode == "side_by_side":
        width = args.width if args.width is not None else config.SIDE_BY_SIDE_WIDTH
        height = args.height if args.height is not None else config.SIDE_BY_SIDE_HEIGHT
    else:
        width = args.width if args.width is not None else config.SINGLE_CAM_WIDTH
        height = args.height if args.height is not None else config.SINGLE_CAM_HEIGHT

    return StereoCamera(
        mode=args.mode,
        stereo_id=args.stereo_id,
        left_id=args.left_id,
        right_id=args.right_id,
        width=width,
        height=height,
        swap_lr=args.swap,
        fps=config.DEFAULT_FPS,
    )


class FPSCounter:
    def __init__(self, window: int = 20):
        self._times = deque(maxlen=window)
        self.fps = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        self._times.append(now)
        if len(self._times) >= 2:
            dt = self._times[-1] - self._times[0]
            if dt > 0:
                self.fps = (len(self._times) - 1) / dt
        return self.fps


def draw_fps(frame: np.ndarray, fps: float, position: str = "top_right") -> np.ndarray:
    label = f"FPS: {fps:5.1f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    h, w = frame.shape[:2]
    pad = 8
    if position == "top_right":
        x1 = max(0, w - tw - pad * 2 - 6)
        y1 = 6
    elif position == "bottom_right":
        x1 = max(0, w - tw - pad * 2 - 6)
        y1 = max(0, h - th - pad * 2 - 6)
    else:
        x1 = 6
        y1 = 6
    x2 = min(w - 1, x1 + tw + pad * 2)
    y2 = min(h - 1, y1 + th + pad * 2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.putText(
        frame,
        label,
        (x1 + pad, y2 - pad),
        font,
        scale,
        (0, 255, 0),
        thickness,
        cv2.LINE_AA,
    )
    return frame


_INIT_WINDOWS = set()


def show_window(win_name: str, frame: np.ndarray, max_w: int = 1280, max_h: int = 720):
    h, w = frame.shape[:2]
    if win_name not in _INIT_WINDOWS:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        scale = min(1.0, max_w / max(1, w), max_h / max(1, h))
        cv2.resizeWindow(win_name, max(320, int(w * scale)), max(200, int(h * scale)))
        _INIT_WINDOWS.add(win_name)
    cv2.imshow(win_name, frame)
