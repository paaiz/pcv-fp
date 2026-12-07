from pathlib import Path
import cv2
import numpy as np


def save_calibration_yaml(filepath: str | Path, params: dict) -> None:

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    fs = cv2.FileStorage(str(filepath), cv2.FILE_STORAGE_WRITE)
    try:
        matrix_keys = [
            "mtx_left",
            "dist_left",
            "mtx_right",
            "dist_right",
            "R",
            "T",
            "E",
            "F",
            "R1",
            "R2",
            "P1",
            "P2",
            "Q",
            "image_size",
        ]
        for key in matrix_keys:
            if key in params and params[key] is not None:
                arr = np.asarray(params[key], dtype=np.float64)
                fs.write(key, arr)


        for meta_key in (
            "unit",
            "baseline_cm",
            "focal_length_px",
            "rms_left",
            "rms_right",
            "rms_stereo",
            "chessboard_cols",
            "chessboard_rows",
            "square_size_cm",
            "num_pairs",
        ):
            if meta_key in params and params[meta_key] is not None:
                val = params[meta_key]
                if isinstance(val, (int, float, str)):
                    fs.write(meta_key, val)
    finally:
        fs.release()


def load_calibration_yaml(
    filepath: str | Path, auto_convert_to_cm: bool = True
) -> dict:


    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File kalibrasi tidak ditemukan: {filepath}")

    fs = cv2.FileStorage(str(filepath), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise RuntimeError(f"Gagal membuka file kalibrasi YAML: {filepath}")

    try:
        params = {}
        matrix_keys = [
            "mtx_left",
            "dist_left",
            "mtx_right",
            "dist_right",
            "R",
            "T",
            "E",
            "F",
            "R1",
            "R2",
            "P1",
            "P2",
            "Q",
            "image_size",
        ]
        for key in matrix_keys:
            node = fs.getNode(key)
            if not node.empty():
                params[key] = node.mat()

        unit_node = fs.getNode("unit")
        unit = unit_node.string() if not unit_node.empty() else ""

        for meta_key in (
            "baseline_cm",
            "focal_length_px",
            "rms_left",
            "rms_right",
            "rms_stereo",
            "square_size_cm",
        ):
            node = fs.getNode(meta_key)
            if not node.empty():
                params[meta_key] = float(node.real())

        for int_key in ("chessboard_cols", "chessboard_rows", "num_pairs"):
            node = fs.getNode(int_key)
            if not node.empty():
                params[int_key] = int(node.real())
    finally:
        fs.release()


    img_sz = params["image_size"].flatten()
    params["image_size_tuple"] = (int(round(img_sz[0])), int(round(img_sz[1])))


    focal_px = float(params["P1"][0, 0])
    params["focal_length_px"] = focal_px


    if abs(params["P2"][0, 3]) > 1e-9:
        baseline_raw = abs(float(params["P2"][0, 3])) / focal_px
    else:
        baseline_raw = float(np.linalg.norm(params["T"]))


    scale_to_cm = 1.0
    if unit == "m":
        scale_to_cm = 100.0
    elif unit == "" and auto_convert_to_cm and baseline_raw < 1.0:


        scale_to_cm = 100.0

    params["scale_to_cm"] = scale_to_cm
    params["unit"] = "cm" if (unit == "cm" or scale_to_cm == 100.0) else (unit or "cm")
    params["baseline_cm"] = baseline_raw * scale_to_cm


    Q_cm = params["Q"].copy().astype(np.float64)
    if scale_to_cm != 1.0:
        Q_cm[3, 2] = Q_cm[3, 2] / scale_to_cm
    params["Q_cm"] = Q_cm

    return params


class StereoRectifier:


    def __init__(self, calib: dict, target_size: tuple[int, int] | None = None):
        self.calib = calib
        calib_w, calib_h = calib["image_size_tuple"]
        self.image_size = target_size if target_size is not None else (calib_w, calib_h)


        self.need_resize = self.image_size != (calib_w, calib_h)
        self.calib_size = (calib_w, calib_h)

        self.map1_left, self.map2_left = cv2.initUndistortRectifyMap(
            calib["mtx_left"],
            calib["dist_left"],
            calib["R1"],
            calib["P1"],
            self.calib_size,
            cv2.CV_16SC2,
        )
        self.map1_right, self.map2_right = cv2.initUndistortRectifyMap(
            calib["mtx_right"],
            calib["dist_right"],
            calib["R2"],
            calib["P2"],
            self.calib_size,
            cv2.CV_16SC2,
        )

    def rectify(self, frame_left: np.ndarray, frame_right: np.ndarray):

        if (frame_left.shape[1], frame_left.shape[0]) != self.calib_size:
            frame_left = cv2.resize(frame_left, self.calib_size)
        if (frame_right.shape[1], frame_right.shape[0]) != self.calib_size:
            frame_right = cv2.resize(frame_right, self.calib_size)

        rect_left = cv2.remap(
            frame_left, self.map1_left, self.map2_left, cv2.INTER_LINEAR
        )
        rect_right = cv2.remap(
            frame_right, self.map1_right, self.map2_right, cv2.INTER_LINEAR
        )
        return rect_left, rect_right


def draw_epipolar_lines(
    rect_left: np.ndarray,
    rect_right: np.ndarray,
    num_lines: int = 16,
    show_labels: bool = True,
) -> np.ndarray:


    combined = np.hstack([rect_left.copy(), rect_right.copy()])
    h, w_total = combined.shape[:2]
    w_single = rect_left.shape[1]


    cv2.line(combined, (w_single, 0), (w_single, h), (255, 255, 255), 2)

    step = max(1, h // (num_lines + 1))
    colors = [
        (0, 255, 0),
        (0, 255, 255),
        (255, 200, 0),
        (255, 100, 255),
    ]
    for i in range(1, num_lines + 1):
        y = i * step
        if y >= h:
            break
        color = colors[(i - 1) % len(colors)]
        cv2.line(combined, (0, y), (w_total - 1, y), color, 1, cv2.LINE_AA)
        if show_labels and i % 2 == 1:
            cv2.putText(
                combined,
                f"y={y}",
                (6, max(12, y - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )

    if show_labels:
        cv2.putText(
            combined,
            "RECTIFIED LEFT",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            combined,
            "RECTIFIED RIGHT",
            (w_single + 10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return combined


def evaluate_epipolar_alignment(
    rect_left: np.ndarray,
    rect_right: np.ndarray,
    chessboard_size: tuple[int, int] | None = None,
) -> dict:


    gray_l = (
        cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
        if rect_left.ndim == 3
        else rect_left
    )
    gray_r = (
        cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)
        if rect_right.ndim == 3
        else rect_right
    )

    method = "ORB"
    pts_l = []
    pts_r = []

    if chessboard_size is not None:
        ret_l, corners_l = cv2.findChessboardCorners(gray_l, chessboard_size, None)
        ret_r, corners_r = cv2.findChessboardCorners(gray_r, chessboard_size, None)
        if ret_l and ret_r:
            criteria = (
                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001,
            )
            corners_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria)
            corners_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria)
            pts_l = corners_l.reshape(-1, 2)
            pts_r = corners_r.reshape(-1, 2)
            method = "Chessboard"

    if len(pts_l) == 0:
        orb = cv2.ORB_create(nfeatures=600)
        kp_l, des_l = orb.detectAndCompute(gray_l, None)
        kp_r, des_r = orb.detectAndCompute(gray_r, None)
        if des_l is not None and des_r is not None and len(des_l) >= 10 and len(des_r) >= 10:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = sorted(bf.match(des_l, des_r), key=lambda m: m.distance)
            good = matches[: min(80, len(matches))]
            for m in good:
                p_l = kp_l[m.queryIdx].pt
                p_r = kp_r[m.trainIdx].pt

                if p_l[0] >= p_r[0] - 5 and abs(p_l[1] - p_r[1]) < 25:
                    pts_l.append(p_l)
                    pts_r.append(p_r)
            pts_l = np.asarray(pts_l, dtype=np.float64)
            pts_r = np.asarray(pts_r, dtype=np.float64)

    if len(pts_l) == 0:
        return {
            "method": method,
            "num_matches": 0,
            "mean_dy_px": float("nan"),
            "max_dy_px": float("nan"),
            "pts_left": np.empty((0, 2)),
            "pts_right": np.empty((0, 2)),
        }

    dy = np.abs(pts_l[:, 1] - pts_r[:, 1])
    return {
        "method": method,
        "num_matches": int(len(dy)),
        "mean_dy_px": float(np.mean(dy)),
        "max_dy_px": float(np.max(dy)),
        "pts_left": pts_l,
        "pts_right": pts_r,
    }


class StereoDepthEstimator:


    def __init__(
        self,
        calib: dict,
        min_disparity: int = 0,
        num_disparities: int = 96,
        block_size: int = 7,
        uniqueness_ratio: int = 10,
        speckle_window_size: int = 100,
        speckle_range: int = 32,
        disp12_max_diff: int = 1,
        min_depth_cm: float = 40.0,
        max_depth_cm: float = 600.0,
    ):
        self.calib = calib
        self.focal_px = float(calib["focal_length_px"])
        self.baseline_cm = float(calib["baseline_cm"])
        self.Q_cm = calib["Q_cm"]
        self.P1 = calib["P1"]
        self.cx = float(self.P1[0, 2])
        self.cy = float(self.P1[1, 2])
        self.min_depth_cm = float(min_depth_cm)
        self.max_depth_cm = float(max_depth_cm)

        self.min_disparity = int(min_disparity)
        self.num_disparities = self._sanitize_num_disp(num_disparities)
        self.block_size = self._sanitize_block_size(block_size)
        self.uniqueness_ratio = int(uniqueness_ratio)
        self.speckle_window_size = int(speckle_window_size)
        self.speckle_range = int(speckle_range)
        self.disp12_max_diff = int(disp12_max_diff)

        self.matcher = self._build_matcher()

    @staticmethod
    def _sanitize_num_disp(val: int) -> int:
        val = max(16, int(val))
        return ((val + 15) // 16) * 16

    @staticmethod
    def _sanitize_block_size(val: int) -> int:
        val = max(3, min(21, int(val)))
        if val % 2 == 0:
            val += 1
        return val

    def _build_matcher(self):
        cn = 1
        p1 = 8 * cn * (self.block_size ** 2)
        p2 = 32 * cn * (self.block_size ** 2)
        return cv2.StereoSGBM_create(
            minDisparity=self.min_disparity,
            numDisparities=self.num_disparities,
            blockSize=self.block_size,
            P1=p1,
            P2=p2,
            disp12MaxDiff=self.disp12_max_diff,
            uniquenessRatio=self.uniqueness_ratio,
            speckleWindowSize=self.speckle_window_size,
            speckleRange=self.speckle_range,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def update_params(
        self,
        num_disparities: int | None = None,
        block_size: int | None = None,
        uniqueness_ratio: int | None = None,
    ):
        changed = False
        if num_disparities is not None:
            nd = self._sanitize_num_disp(num_disparities)
            if nd != self.num_disparities:
                self.num_disparities = nd
                changed = True
        if block_size is not None:
            bs = self._sanitize_block_size(block_size)
            if bs != self.block_size:
                self.block_size = bs
                changed = True
        if uniqueness_ratio is not None:
            ur = max(0, int(uniqueness_ratio))
            if ur != self.uniqueness_ratio:
                self.uniqueness_ratio = ur
                changed = True
        if changed:
            self.matcher = self._build_matcher()

    def compute_disparity(
        self, rect_left: np.ndarray, rect_right: np.ndarray
    ) -> np.ndarray:


        gray_l = (
            cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
            if rect_left.ndim == 3
            else rect_left
        )
        gray_r = (
            cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)
            if rect_right.ndim == 3
            else rect_right
        )


        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_l = clahe.apply(gray_l)
        gray_r = clahe.apply(gray_r)

        disp_fixed = self.matcher.compute(gray_l, gray_r)
        disparity = disp_fixed.astype(np.float32) / 16.0


        disparity = cv2.medianBlur(disparity, 5)
        return disparity

    def disparity_to_depth_cm(self, disparity: np.ndarray) -> np.ndarray:


        depth_cm = np.full(disparity.shape, np.nan, dtype=np.float32)
        valid = disparity > 0.5
        z_vals = (self.focal_px * self.baseline_cm) / disparity[valid]
        depth_cm[valid] = z_vals

        out_of_range = (depth_cm < self.min_depth_cm) | (depth_cm > self.max_depth_cm)
        depth_cm[out_of_range] = np.nan
        return depth_cm

    def compute_3d_points_cm(self, disparity: np.ndarray) -> np.ndarray:


        points_3d = cv2.reprojectImageTo3D(disparity, self.Q_cm)
        return points_3d

    def colorize_disparity(self, disparity: np.ndarray) -> np.ndarray:

        valid = disparity > 0.5
        vis = np.zeros(disparity.shape, dtype=np.uint8)
        if np.any(valid):
            d_min = max(0.5, float(self.min_disparity))
            d_max = float(self.min_disparity + self.num_disparities)
            norm = np.clip((disparity - d_min) / max(1.0, d_max - d_min), 0.0, 1.0)
            vis[valid] = (norm[valid] * 255.0).astype(np.uint8)

        colored = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
        colored[~valid] = (20, 20, 20)
        return colored


    def robust_depth_in_roi(
        self,
        depth_cm: np.ndarray,
        bbox: tuple[int, int, int, int],
        inner_margin: float = 0.2,
    ) -> float:


        h_img, w_img = depth_cm.shape[:2]
        x, y, w, h = bbox
        mx = int(w * inner_margin)
        my = int(h * inner_margin)
        x1 = max(0, x + mx)
        y1 = max(0, y + my)
        x2 = min(w_img, x + w - mx)
        y2 = min(h_img, y + h - my)
        if x2 <= x1 or y2 <= y1:
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w_img, x + w)
            y2 = min(h_img, y + h)

        patch = depth_cm[y1:y2, x1:x2]
        valid = patch[np.isfinite(patch)]
        if valid.size < 5:
            return float("nan")


        lo, hi = np.percentile(valid, [25, 65])
        core = valid[(valid >= lo) & (valid <= hi)]
        if core.size == 0:
            return float(np.median(valid))
        return float(np.median(core))

    def robust_depth_at_point(
        self, depth_cm: np.ndarray, x: float, y: float, radius: int = 7
    ) -> float:

        h_img, w_img = depth_cm.shape[:2]
        cx, cy = int(round(x)), int(round(y))
        x1 = max(0, cx - radius)
        y1 = max(0, cy - radius)
        x2 = min(w_img, cx + radius + 1)
        y2 = min(h_img, cy + radius + 1)
        patch = depth_cm[y1:y2, x1:x2]
        valid = patch[np.isfinite(patch)]
        if valid.size == 0:
            return float("nan")
        return float(np.median(valid))

    def pixel_size_to_cm(self, pixel_length: float, depth_cm: float) -> float:


        if not np.isfinite(depth_cm) or depth_cm <= 0:
            return float("nan")
        return float((pixel_length * depth_cm) / self.focal_px)

    def pixel_to_3d_cm(self, u: float, v: float, depth_cm: float) -> np.ndarray:

        x_cm = ((u - self.cx) * depth_cm) / self.focal_px
        y_cm = ((v - self.cy) * depth_cm) / self.focal_px
        return np.array([x_cm, y_cm, depth_cm], dtype=np.float64)

    def measure_3d_segment_cm(
        self,
        pt1: tuple[float, float],
        pt2: tuple[float, float],
        depth_cm: np.ndarray,
        fixed_depth_cm: float | None = None,
    ) -> float:


        if fixed_depth_cm is not None and np.isfinite(fixed_depth_cm):
            px_dist = float(np.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1]))
            return self.pixel_size_to_cm(px_dist, fixed_depth_cm)

        z1 = self.robust_depth_at_point(depth_cm, pt1[0], pt1[1], radius=9)
        z2 = self.robust_depth_at_point(depth_cm, pt2[0], pt2[1], radius=9)
        if not (np.isfinite(z1) and np.isfinite(z2)):
            return float("nan")

        p1_3d = self.pixel_to_3d_cm(pt1[0], pt1[1], z1)
        p2_3d = self.pixel_to_3d_cm(pt2[0], pt2[1], z2)
        return float(np.linalg.norm(p2_3d - p1_3d))
