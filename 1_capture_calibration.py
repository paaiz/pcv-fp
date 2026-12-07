import argparse
import time
from pathlib import Path
import cv2
import numpy as np

import config
from utils.stereo_camera import (
    FPSCounter,
    add_camera_args,
    create_camera_from_args,
    draw_fps,
    show_window,
)


def get_next_index(left_dir: Path) -> int:
    existing = sorted(left_dir.glob("left_*.png"))
    if not existing:
        return 1
    nums = []
    for p in existing:
        try:
            nums.append(int(p.stem.split("_")[-1]))
        except ValueError:
            pass
    return (max(nums) + 1) if nums else 1


def main():
    parser = argparse.ArgumentParser(
        description="Ambil pasangan gambar chessboard untuk kalibrasi stereo camera."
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
        "--target",
        type=int,
        default=25,
        help="Target jumlah pasangan gambar kalibrasi (default: 25).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Jeda antar tangkapan pada mode Auto-Capture dalam detik (default: 2.0).",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Hapus gambar kalibrasi lama sebelum mulai mengambil gambar baru.",
    )
    add_camera_args(parser)
    args = parser.parse_args()

    chessboard_size = (args.cols, args.rows)
    left_dir = config.CALIB_IMG_LEFT_DIR
    right_dir = config.CALIB_IMG_RIGHT_DIR
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    if args.clear:
        for p in left_dir.glob("*.png"):
            p.unlink()
        for p in right_dir.glob("*.png"):
            p.unlink()
        print("Gambar kalibrasi lama telah dihapus.")

    saved_files = []
    next_idx = get_next_index(left_dir)
    existing_count = len(list(left_dir.glob("left_*.png")))

    auto_mode = False
    last_capture_time = 0.0
    flash_until = 0.0

    find_flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        + cv2.CALIB_CB_FAST_CHECK
        + cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    print("=" * 68)
    print("  PENGAMBILAN GAMBAR KALIBRASI CHESSBOARD")
    print(f"  Chessboard inner corners : {chessboard_size[0]} x {chessboard_size[1]}")
    print(f"  Folder simpan            : {left_dir.parent}")
    print(f"  Jumlah tersimpan saat ini: {existing_count} / target {args.target}")
    print("  Kontrol: [SPACE] Capture | [A] Auto-Capture | [R] Undo | [Q] Keluar")
    print("=" * 68)

    fps_counter = FPSCounter()
    with create_camera_from_args(args) as cam:
        while True:
            ret, left, right = cam.read()
            if not ret:
                print("Gagal membaca frame dari stereo camera.")
                break

            fps = fps_counter.tick()

            gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

            ret_l, corners_l = cv2.findChessboardCorners(gray_l, chessboard_size, find_flags)
            ret_r, corners_r = cv2.findChessboardCorners(gray_r, chessboard_size, find_flags)
            both_found = bool(ret_l and ret_r)

            vis_l = left.copy()
            vis_r = right.copy()
            if ret_l:
                cv2.drawChessboardCorners(vis_l, chessboard_size, corners_l, ret_l)
            if ret_r:
                cv2.drawChessboardCorners(vis_r, chessboard_size, corners_r, ret_r)

            now = time.time()
            should_save = False
            if auto_mode and both_found and (now - last_capture_time >= args.interval):
                should_save = True


            status_color = (0, 255, 0) if both_found else (0, 80, 255)
            status_text = (
                "CHESSBOARD TERDETEKSI DI KEDUA KAMERA - SIAP CAPTURE"
                if both_found
                else f"Mencari chessboard ({chessboard_size[0]}x{chessboard_size[1]}) | L:{int(ret_l)} R:{int(ret_r)}"
            )

            combined = np.hstack([vis_l, vis_r])
            h, w_total = combined.shape[:2]


            cv2.rectangle(combined, (0, 0), (w_total, 62), (20, 20, 20), -1)
            cv2.putText(
                combined,
                status_text,
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                status_color,
                2,
                cv2.LINE_AA,
            )
            auto_label = f"AUTO: ON ({args.interval:.1f}s)" if auto_mode else "AUTO: OFF"
            cv2.putText(
                combined,
                f"Tersimpan: {existing_count}/{args.target} | {auto_label} | [SPACE] Capture [A] Auto [R] Undo [Q] Keluar",
                (12, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )


            if now < flash_until:
                cv2.rectangle(combined, (0, 0), (w_total - 1, h - 1), (0, 255, 0), 8)

            draw_fps(combined, fps, position="top_right")
            show_window("1. Capture Kalibrasi Stereo Chessboard", combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord(" "):
                if both_found:
                    should_save = True
                else:
                    print("[!] Chessboard belum terdeteksi di kedua kamera secara bersamaan.")
            elif key in (ord("a"), ord("A")):
                auto_mode = not auto_mode
                print(f"Mode Auto-Capture: {'AKTIF' if auto_mode else 'NONAKTIF'}")
            elif key in (ord("r"), ord("R")):
                if saved_files:
                    lp, rp = saved_files.pop()
                    if lp.exists():
                        lp.unlink()
                    if rp.exists():
                        rp.unlink()
                    existing_count = max(0, existing_count - 1)
                    print(f"[Undo] Menghapus {lp.name} & {rp.name}")

            if should_save:
                left_path = left_dir / f"left_{next_idx:03d}.png"
                right_path = right_dir / f"right_{next_idx:03d}.png"
                cv2.imwrite(str(left_path), left)
                cv2.imwrite(str(right_path), right)
                saved_files.append((left_path, right_path))
                next_idx += 1
                existing_count += 1
                last_capture_time = now
                flash_until = now + 0.25
                print(
                    f"[+] Tersimpan pasangan #{existing_count}: {left_path.name} & {right_path.name}"
                )

    cv2.destroyAllWindows()
    print(f"\nSelesai! Total pasangan gambar kalibrasi: {existing_count}")
    if existing_count >= config.MIN_CALIB_PAIRS:
        print("Langkah berikutnya: jalankan `python 2_stereo_calibration.py`")
    else:
        print(
            f"Disarankan minimal {config.MIN_CALIB_PAIRS} pasangan gambar agar hasil kalibrasi akurat."
        )


if __name__ == "__main__":
    main()
