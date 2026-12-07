import argparse
from pathlib import Path
import cv2
import numpy as np

import config
from utils.stereo_math import save_calibration_yaml


def collect_image_pairs(left_dir: Path, right_dir: Path):

    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
    left_files = sorted([p for ext in exts for p in left_dir.glob(ext)])
    right_files = sorted([p for ext in exts for p in right_dir.glob(ext)])

    if len(left_files) == 0 or len(right_files) == 0:
        raise FileNotFoundError(
            f"Gambar kalibrasi tidak ditemukan di {left_dir} atau {right_dir}.\n"
            "Jalankan `python 1_capture_calibration.py` terlebih dahulu."
        )

    if len(left_files) != len(right_files):
        print(
            f"[Peringatan] Jumlah file kiri ({len(left_files)}) != kanan ({len(right_files)}). "
            "Mengambil jumlah minimum yang berpasangan."
        )

    n = min(len(left_files), len(right_files))
    return list(zip(left_files[:n], right_files[:n]))


def calibrate_stereo(
    left_dir: Path,
    right_dir: Path,
    chessboard_size: tuple[int, int],
    square_size_cm: float,
    output_yaml: Path,
    alpha: float = -1.0,
    save_debug_vis: bool = True,
):
    pairs = collect_image_pairs(left_dir, right_dir)
    cols, rows = chessboard_size


    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_size_cm)

    objpoints = []
    imgpoints_left = []
    imgpoints_right = []
    image_size = None

    subpix_criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )
    find_flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    print("=" * 70)
    print("  KALIBRASI MONOKULAR & STEREO CAMERA (OPENCV + NUMPY)")
    print(f"  Chessboard inner corners : {cols} x {rows}")
    print(f"  Ukuran 1 kotak           : {square_size_cm:.3f} cm")
    print(f"  Total pasangan ditemukan : {len(pairs)}")
    print("=" * 70)

    sample_vis = None

    for idx, (lp, rp) in enumerate(pairs, start=1):
        img_l = cv2.imread(str(lp))
        img_r = cv2.imread(str(rp))
        if img_l is None or img_r is None:
            print(f"  [{idx:02d}] SKIP (gagal baca): {lp.name}")
            continue

        if img_l.shape != img_r.shape:
            img_r = cv2.resize(img_r, (img_l.shape[1], img_l.shape[0]))

        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
        image_size = (gray_l.shape[1], gray_l.shape[0])

        ret_l, corners_l = cv2.findChessboardCorners(gray_l, chessboard_size, find_flags)
        ret_r, corners_r = cv2.findChessboardCorners(gray_r, chessboard_size, find_flags)

        if ret_l and ret_r:
            corners_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), subpix_criteria)
            corners_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), subpix_criteria)

            objpoints.append(objp)
            imgpoints_left.append(corners_l)
            imgpoints_right.append(corners_r)
            print(f"  [{idx:02d}] OK   : {lp.name} & {rp.name}")

            if sample_vis is None and save_debug_vis:
                vl = img_l.copy()
                vr = img_r.copy()
                cv2.drawChessboardCorners(vl, chessboard_size, corners_l, True)
                cv2.drawChessboardCorners(vr, chessboard_size, corners_r, True)
                sample_vis = np.hstack([vl, vr])
        else:
            print(
                f"  [{idx:02d}] SKIP : {lp.name} (L:{ret_l}, R:{ret_r})"
            )

    num_valid = len(objpoints)
    if num_valid < 5:
        raise RuntimeError(
            f"Hanya {num_valid} pasangan gambar valid (minimal 5, disarankan >= 15). "
            "Periksa --cols/--rows atau ambil ulang gambar chessboard."
        )

    print(f"\n[1/3] Kalibrasi Monokular Kamera Kiri ({num_valid} gambar)...")
    rms_left, mtx_left, dist_left, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints_left, image_size, None, None
    )
    print(f"      RMS Reprojection Error Kiri  : {rms_left:.4f} px")

    print(f"[2/3] Kalibrasi Monokular Kamera Kanan ({num_valid} gambar)...")
    rms_right, mtx_right, dist_right, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints_right, image_size, None, None
    )
    print(f"      RMS Reprojection Error Kanan : {rms_right:.4f} px")

    print("[3/3] Kalibrasi Stereo & Stereo Rectification...")
    stereo_criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-5,
    )
    stereo_flags = cv2.CALIB_FIX_INTRINSIC
    rms_stereo, mtx_left, dist_left, mtx_right, dist_right, R, T, E, F = cv2.stereoCalibrate(
        objpoints,
        imgpoints_left,
        imgpoints_right,
        mtx_left,
        dist_left,
        mtx_right,
        dist_right,
        image_size,
        criteria=stereo_criteria,
        flags=stereo_flags,
    )

    R1, R2, P1, P2, Q, roi_left, roi_right = cv2.stereoRectify(
        mtx_left,
        dist_left,
        mtx_right,
        dist_right,
        image_size,
        R,
        T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=alpha,
    )

    focal_px = float(P1[0, 0])
    baseline_cm = abs(float(P2[0, 3])) / focal_px if abs(P2[0, 3]) > 1e-9 else float(np.linalg.norm(T))

    params = {
        "mtx_left": mtx_left,
        "dist_left": dist_left,
        "mtx_right": mtx_right,
        "dist_right": dist_right,
        "R": R,
        "T": T,
        "E": E,
        "F": F,
        "R1": R1,
        "R2": R2,
        "P1": P1,
        "P2": P2,
        "Q": Q,
        "image_size": np.array([[float(image_size[0])], [float(image_size[1])]], dtype=np.float64),
        "unit": "cm",
        "baseline_cm": baseline_cm,
        "focal_length_px": focal_px,
        "rms_left": float(rms_left),
        "rms_right": float(rms_right),
        "rms_stereo": float(rms_stereo),
        "chessboard_cols": int(cols),
        "chessboard_rows": int(rows),
        "square_size_cm": float(square_size_cm),
        "num_pairs": int(num_valid),
    }

    save_calibration_yaml(output_yaml, params)

    if sample_vis is not None:
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        vis_path = config.OUTPUT_DIR / "calibration_chessboard_sample.png"
        cv2.imwrite(str(vis_path), sample_vis)

    print("\n" + "=" * 70)
    print("  HASIL KALIBRASI STEREO")
    print("=" * 70)
    print(f"  File YAML tersimpan      : {output_yaml}")
    print(f"  Resolusi per kamera      : {image_size[0]} x {image_size[1]}")
    print(f"  Pasangan gambar valid    : {num_valid} / {len(pairs)}")
    print(f"  RMS Error Kamera Kiri    : {rms_left:.4f} px  (target ideal < 0.5 px)")
    print(f"  RMS Error Kamera Kanan   : {rms_right:.4f} px  (target ideal < 0.5 px)")
    print(f"  RMS Error Stereo         : {rms_stereo:.4f} px  (target ideal < 0.8 px)")
    print(f"  Focal Length (P1 fx=fy)  : {focal_px:.2f} px")
    print(f"  Baseline (B)             : {baseline_cm:.3f} cm  (||T|| = {float(np.linalg.norm(T)):.3f} cm)")
    print(f"  Vektor Translasi T (cm)  : {T.flatten().round(4)}")
    print("  Matriks Intrinsik Kiri (mtx_left):")
    print(np.array2string(mtx_left, precision=3, suppress_small=True))
    print("  Matriks Intrinsik Kanan (mtx_right):")
    print(np.array2string(mtx_right, precision=3, suppress_small=True))
    print("=" * 70)
    print("Langkah berikutnya: jalankan `python 3_verify_rectification.py`")
    return params


def main():
    parser = argparse.ArgumentParser(
        description="Kalibrasi monokular & stereo camera dari pasangan gambar chessboard."
    )
    parser.add_argument(
        "--left-dir",
        type=Path,
        default=config.CALIB_IMG_LEFT_DIR,
        help="Folder gambar chessboard kamera kiri.",
    )
    parser.add_argument(
        "--right-dir",
        type=Path,
        default=config.CALIB_IMG_RIGHT_DIR,
        help="Folder gambar chessboard kamera kanan.",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=config.CHESSBOARD_COLS,
        help="Jumlah inner corners horizontal chessboard.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=config.CHESSBOARD_ROWS,
        help="Jumlah inner corners vertikal chessboard.",
    )
    parser.add_argument(
        "--square-size",
        type=float,
        default=config.SQUARE_SIZE_CM,
        help="Ukuran fisik 1 kotak chessboard dalam cm (default: 2.5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.CALIB_OUTPUT_PATH,
        help="Path output file YAML kalibrasi.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=-1.0,
        help="Parameter alpha stereoRectify (-1=default seimbang/FOV terjaga, 0=crop penuh, 1=semua piksel).",
    )
    args = parser.parse_args()

    calibrate_stereo(
        left_dir=args.left_dir,
        right_dir=args.right_dir,
        chessboard_size=(args.cols, args.rows),
        square_size_cm=args.square_size,
        output_yaml=args.output,
        alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
