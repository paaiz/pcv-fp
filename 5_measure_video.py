import argparse
import csv
import json
from collections import deque
from pathlib import Path
import cv2
import numpy as np

import config
from utils.stereo_camera import FPSCounter, StereoVideoReader, draw_fps, show_window
from utils.stereo_math import (
    StereoDepthEstimator,
    StereoRectifier,
    load_calibration_yaml,
)


class OpticalFlowBoxTracker:


    def __init__(self, bbox: tuple[int, int, int, int], gray_frame: np.ndarray):
        self.bbox = [float(b) for b in bbox]
        self.prev_gray = gray_frame.copy()
        self.points = self._detect_points(gray_frame)
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

    def _detect_points(self, gray: np.ndarray) -> np.ndarray | None:
        h_img, w_img = gray.shape[:2]
        x, y, w, h = [int(round(v)) for v in self.bbox]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_img, x + w)
        y2 = min(h_img, y + h)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None

        mask = np.zeros_like(gray)
        mask[y1:y2, x1:x2] = 255
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=60,
            qualityLevel=0.05,
            minDistance=5,
            mask=mask,
        )
        return pts

    def update(self, gray_frame: np.ndarray) -> tuple[int, int, int, int]:
        h_img, w_img = gray_frame.shape[:2]

        if self.points is None or len(self.points) < 6:
            self.points = self._detect_points(self.prev_gray)

        if self.points is not None and len(self.points) >= 4:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray_frame, self.points, None, **self.lk_params
            )
            if next_pts is not None and status is not None:
                good_old = self.points[status.flatten() == 1]
                good_new = next_pts[status.flatten() == 1]

                if len(good_new) >= 4:
                    diffs = good_new.reshape(-1, 2) - good_old.reshape(-1, 2)
                    dx = float(np.median(diffs[:, 0]))
                    dy = float(np.median(diffs[:, 1]))


                    dx = float(np.clip(dx, -25.0, 25.0))
                    dy = float(np.clip(dy, -25.0, 25.0))

                    self.bbox[0] = float(np.clip(self.bbox[0] + dx, 0, w_img - self.bbox[2]))
                    self.bbox[1] = float(np.clip(self.bbox[1] + dy, 0, h_img - self.bbox[3]))
                    self.points = good_new.reshape(-1, 1, 2)
                else:
                    self.points = self._detect_points(gray_frame)

        self.prev_gray = gray_frame.copy()
        if self.points is None or len(self.points) < 10:
            self.points = self._detect_points(gray_frame)

        return self.get_int_bbox()

    def get_int_bbox(self) -> tuple[int, int, int, int]:
        return (
            int(round(self.bbox[0])),
            int(round(self.bbox[1])),
            max(4, int(round(self.bbox[2]))),
            max(4, int(round(self.bbox[3]))),
        )


class OpticalFlowSegmentTracker:


    def __init__(
        self,
        pt1: tuple[float, float],
        pt2: tuple[float, float],
        gray_frame: np.ndarray,
    ):
        self.pts = np.array([[pt1], [pt2]], dtype=np.float32)
        self.prev_gray = gray_frame.copy()
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

    def update(self, gray_frame: np.ndarray):
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray_frame, self.pts, None, **self.lk_params
        )
        if next_pts is not None and status is not None and np.all(status.flatten() == 1):
            h_img, w_img = gray_frame.shape[:2]
            next_pts[:, 0, 0] = np.clip(next_pts[:, 0, 0], 0, w_img - 1)
            next_pts[:, 0, 1] = np.clip(next_pts[:, 0, 1], 0, h_img - 1)
            self.pts = next_pts
        self.prev_gray = gray_frame.copy()
        return self.get_points()

    def get_points(self):
        p1 = (float(self.pts[0, 0, 0]), float(self.pts[0, 0, 1]))
        p2 = (float(self.pts[1, 0, 0]), float(self.pts[1, 0, 1]))
        return p1, p2


def select_start_frame_interactive(
    reader: StereoVideoReader, rectifier: StereoRectifier
) -> int:


    win = "Pilih Frame Referensi - [SPACE] Pause/Play | [ENTER] Pilih | [Q] Batal"
    paused = False
    current_idx = 0
    last_rect_l = None
    fps_counter = FPSCounter()

    while True:
        if not paused:
            ret, raw_l, raw_r = reader.read()
            if not ret:
                reader.seek(0)
                current_idx = 0
                continue
            last_rect_l, _ = rectifier.rectify(raw_l, raw_r)
            current_idx += 1
            fps_counter.tick()

        if last_rect_l is not None:
            vis = last_rect_l.copy()
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 46), (20, 20, 20), -1)
            status = "PAUSED" if paused else "PLAYING"
            cv2.putText(
                vis,
                f"Frame {current_idx}/{reader.frame_count} [{status}] - Tekan [ENTER] untuk mulai ukur",
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                "[SPACE] Pause/Play | [A/D] Mundur/Maju 10 frame | [Q] Keluar",
                (10, 39),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            draw_fps(vis, fps_counter.fps, position="bottom_right")
            show_window(win, vis)

        key = cv2.waitKey(30 if not paused else 50) & 0xFF
        if key == ord(" "):
            paused = not paused
        elif key in (13, 10):
            cv2.destroyWindow(win)
            return max(0, current_idx - 1)
        elif key in (ord("a"), ord("A")):
            current_idx = max(0, current_idx - 10)
            reader.seek(current_idx)
            ret, raw_l, raw_r = reader.read()
            if ret:
                last_rect_l, _ = rectifier.rectify(raw_l, raw_r)
            paused = True
        elif key in (ord("d"), ord("D")):
            current_idx = min(max(0, reader.frame_count - 1), current_idx + 10)
            reader.seek(current_idx)
            ret, raw_l, raw_r = reader.read()
            if ret:
                last_rect_l, _ = rectifier.rectify(raw_l, raw_r)
            paused = True
        elif key in (ord("q"), ord("Q"), 27):
            cv2.destroyWindow(win)
            raise SystemExit("Dibatalkan oleh pengguna.")


def select_two_points_interactive(frame: np.ndarray, title: str):

    pts = []
    vis_base = frame.copy()
    cv2.rectangle(vis_base, (0, 0), (vis_base.shape[1], 44), (20, 20, 20), -1)
    cv2.putText(
        vis_base,
        "Klik 2 ujung sisi PANJANG/KEDALAMAN objek (atau tekan [ESC] untuk lewati)",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((float(x), float(y)))

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, min(1280, frame.shape[1]), min(720, frame.shape[0]))
    cv2.setMouseCallback(title, on_mouse)

    while True:
        vis = vis_base.copy()
        for i, p in enumerate(pts):
            pi = (int(p[0]), int(p[1]))
            cv2.circle(vis, pi, 5, (0, 0, 255), -1)
            cv2.putText(
                vis,
                f"P{i+1}",
                (pi[0] + 6, pi[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )
        if len(pts) == 2:
            cv2.line(
                vis,
                (int(pts[0][0]), int(pts[0][1])),
                (int(pts[1][0]), int(pts[1][1])),
                (0, 255, 255),
                2,
            )
            cv2.putText(
                vis,
                "Tekan [ENTER] konfirmasi | [R] Ulang | [ESC] Lewati",
                (10, vis.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 0),
                2,
            )

        cv2.imshow(title, vis)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyWindow(title)
            return None
        elif key in (ord("r"), ord("R")):
            pts.clear()
        elif key in (13, 10, ord(" ")) and len(pts) == 2:
            cv2.destroyWindow(title)
            return (pts[0], pts[1])


def segment_subject_auto(
    depth_cm: np.ndarray, z_min: float = 100.0, z_max: float = 350.0
):

    mask = np.zeros(depth_cm.shape, dtype=np.uint8)
    valid = np.isfinite(depth_cm) & (depth_cm >= z_min) & (depth_cm <= z_max)
    mask[valid] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 2500:
        return None
    x, y, w, h = cv2.boundingRect(largest)
    return (int(x), int(y), int(w), int(h))


def summarize_series(values: list[float]) -> dict:
    arr = np.array([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {
            "count": 0,
            "median_cm": None,
            "mean_cm": None,
            "std_cm": None,
            "min_cm": None,
            "max_cm": None,
        }
    return {
        "count": int(arr.size),
        "median_cm": round(float(np.median(arr)), 2),
        "mean_cm": round(float(np.mean(arr)), 2),
        "std_cm": round(float(np.std(arr)), 2),
        "min_cm": round(float(np.min(arr)), 2),
        "max_cm": round(float(np.max(arr)), 2),
    }


def draw_measurement_overlay(
    rect_left: np.ndarray,
    disp_color: np.ndarray,
    frame_idx: int,
    total_frames: int,
    focal_px: float,
    baseline_cm: float,
    subj_bbox,
    obj_bbox,
    len_pts,
    metrics: dict,
) -> np.ndarray:

    vis_l = rect_left.copy()
    vis_d = disp_color.copy()
    h, w = vis_l.shape[:2]


    if subj_bbox is not None:
        sx, sy, sw, sh = subj_bbox
        cv2.rectangle(vis_l, (sx, sy), (sx + sw, sy + sh), (0, 255, 0), 2)
        cv2.rectangle(vis_d, (sx, sy), (sx + sw, sy + sh), (0, 255, 0), 1)


        gx = max(6, sx - 10)
        cv2.line(vis_l, (gx, sy), (gx, sy + sh), (0, 255, 0), 2)
        cv2.line(vis_l, (gx - 5, sy), (gx + 5, sy), (0, 255, 0), 2)
        cv2.line(vis_l, (gx - 5, sy + sh), (gx + 5, sy + sh), (0, 255, 0), 2)

        h_str = (
            f"Tinggi: {metrics['subject_height_smooth']:.1f} cm"
            if np.isfinite(metrics["subject_height_smooth"])
            else "Tinggi: --"
        )
        z_str = (
            f"Z: {metrics['subject_depth_smooth']:.1f} cm"
            if np.isfinite(metrics["subject_depth_smooth"])
            else "Z: --"
        )
        label_y = max(22, sy - 8)
        cv2.putText(
            vis_l,
            f"SUBJEK | {h_str} | {z_str}",
            (max(6, sx), label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )


    if obj_bbox is not None:
        ox, oy, ow, oh = obj_bbox
        cv2.rectangle(vis_l, (ox, oy), (ox + ow, oy + oh), (0, 215, 255), 2)
        cv2.rectangle(vis_d, (ox, oy), (ox + ow, oy + oh), (0, 215, 255), 1)

        w_str = (
            f"W:{metrics['object_width_smooth']:.1f}cm"
            if np.isfinite(metrics["object_width_smooth"])
            else "W:--"
        )
        oh_str = (
            f"H:{metrics['object_height_smooth']:.1f}cm"
            if np.isfinite(metrics["object_height_smooth"])
            else "H:--"
        )
        oz_str = (
            f"Z:{metrics['object_depth_smooth']:.1f}cm"
            if np.isfinite(metrics["object_depth_smooth"])
            else "Z:--"
        )
        l_part = ""
        if np.isfinite(metrics["object_length_smooth"]):
            l_part = f" L:{metrics['object_length_smooth']:.1f}cm"

        cv2.putText(
            vis_l,
            f"OBJEK {w_str} {oh_str}{l_part}",
            (max(6, ox), max(40, oy - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 215, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis_l,
            oz_str,
            (max(6, ox), min(h - 10, oy + oh + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 215, 255),
            2,
            cv2.LINE_AA,
        )


    if len_pts is not None:
        p1, p2 = len_pts
        cv2.line(
            vis_l,
            (int(p1[0]), int(p1[1])),
            (int(p2[0]), int(p2[1])),
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.circle(vis_l, (int(p1[0]), int(p1[1])), 4, (255, 0, 255), -1)
        cv2.circle(vis_l, (int(p2[0]), int(p2[1])), 4, (255, 0, 255), -1)


    cv2.rectangle(vis_l, (0, 0), (w, 30), (20, 20, 20), -1)
    cv2.putText(
        vis_l,
        f"PENGUKURAN STEREO | Frame {frame_idx}/{total_frames}",
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.rectangle(vis_d, (0, 0), (w, 30), (20, 20, 20), -1)
    cv2.putText(
        vis_d,
        f"DISPARITY MAP | Z = (f*B)/d | f={focal_px:.1f}px B={baseline_cm:.2f}cm",
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return np.hstack([vis_l, vis_d])


def run_measurement(args):
    calib = load_calibration_yaml(args.calib)
    rectifier = StereoRectifier(calib)
    estimator = StereoDepthEstimator(
        calib=calib,
        min_disparity=config.SGBM_MIN_DISPARITY,
        num_disparities=args.num_disp,
        block_size=args.block_size,
        uniqueness_ratio=config.SGBM_UNIQUENESS_RATIO,
        speckle_window_size=config.SGBM_SPECKLE_WINDOW_SIZE,
        speckle_range=config.SGBM_SPECKLE_RANGE,
        disp12_max_diff=config.SGBM_DISP12_MAX_DIFF,
        min_depth_cm=config.MIN_DEPTH_CM,
        max_depth_cm=config.MAX_DEPTH_CM,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_video = args.output_dir / "measured_video.mp4"
    out_csv = args.output_dir / "measurement_results.csv"
    out_json = args.output_dir / "measurement_summary.json"
    out_snap = args.output_dir / "measurement_snapshot.png"

    print("=" * 70)
    print("  PROGRAM PENGUKURAN SUBJEK & OBJEK (STEREO VIDEO)")
    print(f"  Video input  : {args.video}")
    print(f"  Kalibrasi    : {args.calib}")
    print(
        f"  Parameter    : f = {estimator.focal_px:.2f} px | "
        f"B = {estimator.baseline_cm:.3f} cm | "
        f"SGBM numDisp={estimator.num_disparities}, block={estimator.block_size}"
    )
    print("=" * 70)


    preset_roi = None
    if args.roi_json is not None:
        with open(args.roi_json, "r", encoding="utf-8") as f:
            preset_roi = json.load(f)

    with StereoVideoReader(args.video, args.right_video, swap_lr=args.swap) as reader:
        if preset_roi is not None:
            start_frame = int(preset_roi.get("start_frame", args.start_frame))
        elif args.start_frame >= 0:
            start_frame = args.start_frame
        elif args.no_gui:
            start_frame = 0
        else:
            start_frame = select_start_frame_interactive(reader, rectifier)

        reader.seek(start_frame)
        ret, raw_l0, raw_r0 = reader.read()
        if not ret:
            raise RuntimeError("Gagal membaca frame referensi dari video.")

        rect_l0, rect_r0 = rectifier.rectify(raw_l0, raw_r0)
        gray_l0 = cv2.cvtColor(rect_l0, cv2.COLOR_BGR2GRAY)


        subj_bbox = None
        obj_bbox = None
        len_pts = None

        if preset_roi is not None:
            if "subject_bbox" in preset_roi and preset_roi["subject_bbox"]:
                subj_bbox = tuple(int(v) for v in preset_roi["subject_bbox"])
            if "object_bbox" in preset_roi and preset_roi["object_bbox"]:
                obj_bbox = tuple(int(v) for v in preset_roi["object_bbox"])
            if "object_length_pts" in preset_roi and preset_roi["object_length_pts"]:
                p1, p2 = preset_roi["object_length_pts"]
                len_pts = ((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])))
        elif not args.no_gui:
            if not args.auto_subject:
                print("\n[Langkah 1/3] Pilih ROI SUBJEK (Orang: kepala hingga kaki), lalu tekan ENTER.")
                w_subj = "1/3 Pilih ROI SUBJEK (Orang: Kepala - Kaki) lalu ENTER"
                cv2.namedWindow(w_subj, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(w_subj, min(1280, rect_l0.shape[1]), min(720, rect_l0.shape[0]))
                r_subj = cv2.selectROI(
                    w_subj,
                    rect_l0,
                    fromCenter=False,
                    showCrosshair=True,
                )
                cv2.destroyWindow(w_subj)
                if r_subj[2] > 0 and r_subj[3] > 0:
                    subj_bbox = tuple(int(v) for v in r_subj)

            print("[Langkah 2/3] Pilih ROI OBJEK yang dipegang (Lebar & Tinggi), lalu tekan ENTER.")
            w_obj = "2/3 Pilih ROI OBJEK (Lebar & Tinggi) lalu ENTER"
            cv2.namedWindow(w_obj, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(w_obj, min(1280, rect_l0.shape[1]), min(720, rect_l0.shape[0]))
            r_obj = cv2.selectROI(
                w_obj,
                rect_l0,
                fromCenter=False,
                showCrosshair=True,
            )
            cv2.destroyWindow(w_obj)
            if r_obj[2] > 0 and r_obj[3] > 0:
                obj_bbox = tuple(int(v) for v in r_obj)

            print("[Langkah 3/3] (Opsional) Klik 2 ujung sisi panjang/kedalaman objek, atau tekan ESC untuk lewati.")
            len_pts = select_two_points_interactive(
                rect_l0, "3/3 Opsional: Sisi Panjang/Kedalaman 3D Objek"
            )


            saved_roi_path = args.output_dir / "last_roi_selection.json"
            with open(saved_roi_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "start_frame": start_frame,
                        "subject_bbox": list(subj_bbox) if subj_bbox else None,
                        "object_bbox": list(obj_bbox) if obj_bbox else None,
                        "object_length_pts": [list(len_pts[0]), list(len_pts[1])]
                        if len_pts
                        else None,
                    },
                    f,
                    indent=2,
                )
            print(f"Pilihan ROI disimpan ke {saved_roi_path} (gunakan --roi-json untuk ulang otomatis).")


        subj_tracker = OpticalFlowBoxTracker(subj_bbox, gray_l0) if subj_bbox else None
        obj_tracker = OpticalFlowBoxTracker(obj_bbox, gray_l0) if obj_bbox else None
        len_tracker = (
            OpticalFlowSegmentTracker(len_pts[0], len_pts[1], gray_l0)
            if len_pts
            else None
        )


        cw, ch = rectifier.calib_size
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video), fourcc, reader.fps, (cw * 2, ch))

        csv_rows = []
        hist = {
            "subject_depth_cm": [],
            "subject_height_cm": [],
            "object_depth_cm": [],
            "object_width_cm": [],
            "object_height_cm": [],
            "object_length_cm": [],
        }
        win_smooth = {k: deque(maxlen=15) for k in hist}


        reader.seek(start_frame)
        processed = 0
        best_snapshot = None
        snapshot_target = max(1, min(15, (reader.frame_count - start_frame) // 2))
        fps_counter = FPSCounter()

        while True:
            ret, raw_l, raw_r = reader.read()
            if not ret:
                break
            if args.max_frames > 0 and processed >= args.max_frames:
                break

            fps = fps_counter.tick()
            frame_num = start_frame + processed
            rect_l, rect_r = rectifier.rectify(raw_l, raw_r)
            gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)

            disparity = estimator.compute_disparity(rect_l, rect_r)
            depth_cm = estimator.disparity_to_depth_cm(disparity)
            disp_color = estimator.colorize_disparity(disparity)


            if args.auto_subject:
                cur_subj = segment_subject_auto(depth_cm)
            elif subj_tracker is not None:
                cur_subj = subj_tracker.update(gray_l) if processed > 0 else subj_tracker.get_int_bbox()
            else:
                cur_subj = None

            if obj_tracker is not None:
                cur_obj = obj_tracker.update(gray_l) if processed > 0 else obj_tracker.get_int_bbox()
            else:
                cur_obj = None

            if len_tracker is not None:
                cur_len_pts = len_tracker.update(gray_l) if processed > 0 else len_tracker.get_points()
            else:
                cur_len_pts = None


            s_depth = float("nan")
            s_height = float("nan")
            if cur_subj is not None:
                s_depth = estimator.robust_depth_in_roi(depth_cm, cur_subj, inner_margin=0.22)
                s_height = estimator.pixel_size_to_cm(cur_subj[3], s_depth)


            o_depth = float("nan")
            o_width = float("nan")
            o_height = float("nan")
            o_length = float("nan")
            if cur_obj is not None:
                o_depth = estimator.robust_depth_in_roi(depth_cm, cur_obj, inner_margin=0.18)
                o_width = estimator.pixel_size_to_cm(cur_obj[2], o_depth)
                o_height = estimator.pixel_size_to_cm(cur_obj[3], o_depth)

            if cur_len_pts is not None:
                o_length = estimator.measure_3d_segment_cm(
                    cur_len_pts[0], cur_len_pts[1], depth_cm, fixed_depth_cm=None
                )

            frame_vals = {
                "subject_depth_cm": s_depth,
                "subject_height_cm": s_height,
                "object_depth_cm": o_depth,
                "object_width_cm": o_width,
                "object_height_cm": o_height,
                "object_length_cm": o_length,
            }
            for k, v in frame_vals.items():
                if np.isfinite(v):
                    hist[k].append(v)
                    win_smooth[k].append(v)

            smooth_metrics = {
                "subject_depth_smooth": float(np.median(win_smooth["subject_depth_cm"]))
                if win_smooth["subject_depth_cm"]
                else float("nan"),
                "subject_height_smooth": float(np.median(win_smooth["subject_height_cm"]))
                if win_smooth["subject_height_cm"]
                else float("nan"),
                "object_depth_smooth": float(np.median(win_smooth["object_depth_cm"]))
                if win_smooth["object_depth_cm"]
                else float("nan"),
                "object_width_smooth": float(np.median(win_smooth["object_width_cm"]))
                if win_smooth["object_width_cm"]
                else float("nan"),
                "object_height_smooth": float(np.median(win_smooth["object_height_cm"]))
                if win_smooth["object_height_cm"]
                else float("nan"),
                "object_length_smooth": float(np.median(win_smooth["object_length_cm"]))
                if win_smooth["object_length_cm"]
                else float("nan"),
            }

            csv_rows.append(
                {
                    "frame": frame_num,
                    **{k: (round(v, 3) if np.isfinite(v) else "") for k, v in frame_vals.items()},
                }
            )

            panel = draw_measurement_overlay(
                rect_l,
                disp_color,
                frame_num,
                reader.frame_count,
                estimator.focal_px,
                estimator.baseline_cm,
                cur_subj,
                cur_obj,
                cur_len_pts,
                smooth_metrics,
            )
            draw_fps(panel, fps, position="bottom_right")
            writer.write(panel)

            if processed == snapshot_target or best_snapshot is None:
                best_snapshot = panel.copy()

            if not args.no_gui:
                show_window("5. Pengukuran Subjek & Objek (Stereo Video) - [Q] Stop", panel)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break

            processed += 1

        writer.release()

    if not args.no_gui:
        cv2.destroyAllWindows()

    if best_snapshot is not None:
        cv2.imwrite(str(out_snap), best_snapshot)


    if csv_rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            fieldnames = list(csv_rows[0].keys())
            csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
            csv_writer.writeheader()
            csv_writer.writerows(csv_rows)


    summary = {
        "video": str(args.video),
        "calibration": str(args.calib),
        "frames_processed": int(processed),
        "focal_length_px": round(estimator.focal_px, 3),
        "baseline_cm": round(estimator.baseline_cm, 3),
        "measurements": {k: summarize_series(v) for k, v in hist.items()},
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


    m = summary["measurements"]
    print("\n" + "=" * 70)
    print("  RINGKASAN HASIL PENGUKURAN VIDEO STEREO")
    print("=" * 70)
    print(f"  Total frame diproses : {processed}")
    if m["subject_height_cm"]["median_cm"] is not None:
        print(
            f"  SUBJEK - Tinggi      : {m['subject_height_cm']['median_cm']:.2f} cm "
            f"(mean {m['subject_height_cm']['mean_cm']:.2f} +/- {m['subject_height_cm']['std_cm']:.2f} cm)"
        )
        print(
            f"  SUBJEK - Jarak (Z)   : {m['subject_depth_cm']['median_cm']:.2f} cm"
        )
    if m["object_width_cm"]["median_cm"] is not None:
        print(
            f"  OBJEK  - Lebar (W)   : {m['object_width_cm']['median_cm']:.2f} cm "
            f"(mean {m['object_width_cm']['mean_cm']:.2f} +/- {m['object_width_cm']['std_cm']:.2f} cm)"
        )
        print(
            f"  OBJEK  - Tinggi (H)  : {m['object_height_cm']['median_cm']:.2f} cm "
            f"(mean {m['object_height_cm']['mean_cm']:.2f} +/- {m['object_height_cm']['std_cm']:.2f} cm)"
        )
        print(
            f"  OBJEK  - Jarak (Z)   : {m['object_depth_cm']['median_cm']:.2f} cm"
        )
    if m["object_length_cm"]["median_cm"] is not None:
        print(
            f"  OBJEK  - Panjang (L) : {m['object_length_cm']['median_cm']:.2f} cm "
            f"(mean {m['object_length_cm']['mean_cm']:.2f} +/- {m['object_length_cm']['std_cm']:.2f} cm)"
        )
    print("-" * 70)
    print(f"  Video hasil          : {out_video}")
    print(f"  Snapshot gambar      : {out_snap}")
    print(f"  Log per-frame (CSV)  : {out_csv}")
    print(f"  Ringkasan (JSON)     : {out_json}")
    print("=" * 70)
    print("Langkah berikutnya: jalankan `python 6_evaluate.py` untuk membandingkan dengan ukuran asli!")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Ukur tinggi subjek dan dimensi objek (cm) dari video stereo camera."
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path file video stereo side-by-side (atau video kiri jika --right-video diisi).",
    )
    parser.add_argument(
        "--right-video",
        type=Path,
        default=None,
        help="Path file video kanan (opsional, jika disimpan terpisah).",
    )
    parser.add_argument(
        "--calib",
        type=Path,
        default=config.CALIB_OUTPUT_PATH,
        help="Path file YAML kalibrasi stereo.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUTPUT_DIR,
        help="Folder penyimpanan output video, CSV, dan JSON.",
    )
    parser.add_argument(
        "--swap",
        action="store_true",
        default=config.SWAP_LEFT_RIGHT,
        help="Tukar sisi kiri dan kanan video.",
    )
    parser.add_argument(
        "--num-disp",
        type=int,
        default=config.SGBM_NUM_DISPARITIES,
        help="Parameter numDisparities SGBM (kelipatan 16, default: 96).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=config.SGBM_BLOCK_SIZE,
        help="Parameter blockSize SGBM (ganjil, default: 7).",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=-1,
        help="Mulai langsung dari index frame tertentu (-1 = pilih interaktif).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Batas jumlah frame yang diproses (0 = seluruh video).",
    )
    parser.add_argument(
        "--roi-json",
        type=Path,
        default=None,
        help="Muat ROI dari file JSON (misal output/last_roi_selection.json).",
    )
    parser.add_argument(
        "--auto-subject",
        action="store_true",
        help="Segmentasi otomatis subjek berdasarkan depth map (tanpa pilih ROI subjek).",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Jalankan tanpa menampilkan jendela GUI.",
    )
    args = parser.parse_args()
    run_measurement(args)


if __name__ == "__main__":
    main()
