import argparse
import platform
import cv2
import numpy as np

from utils.stereo_camera import (
    FPSCounter,
    add_camera_args,
    create_camera_from_args,
    draw_fps,
    show_window,
)


def probe_cameras(max_index: int = 6):
    print("=" * 68)
    print("  PEMINDAIAN PERANGKAT KAMERA YANG TERHUBUNG")
    print("=" * 68)

    found = []
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY

    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue

        ret, frame = cap.read()
        if not ret or frame is None:
            cap.release()
            continue

        default_h, default_w = frame.shape[:2]


        sbs_supported = []
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        for test_w, test_h in [(1920, 1080), (1280, 720), (1280, 480), (2560, 720), (640, 480)]:
            cap.set(cv2.CAP_PROP_FOURCC, mjpg)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, test_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, test_h)
            ok, test_frame = cap.read()
            if ok and test_frame is not None:
                aw, ah = test_frame.shape[1], test_frame.shape[0]
                if (aw, ah) == (test_w, test_h):
                    sbs_supported.append(f"{aw}x{ah}")

        cap.release()
        found.append((idx, default_w, default_h, sbs_supported))
        print(
            f"  [ID {idx}] Default: {default_w}x{default_h} | "
            f"Resolusi teruji: {', '.join(sbs_supported) if sbs_supported else '-'}"
        )

    print("-" * 68)
    if not found:
        print("  Tidak ada kamera yang terdeteksi! Pastikan kabel USB stereo camera terpasang.")
    else:
        print("  REKOMENDASI PENGATURAN DI config.py:")
        sbs_candidates = [
            f for f in found if "1280x480" in f[3] or "2560x720" in f[3] or f[1] >= 2 * f[2]
        ]
        if sbs_candidates:
            idx, dw, dh, res_list = sbs_candidates[-1]
            rec_w, rec_h = (1280, 480) if "1280x480" in res_list else (dw, dh)
            print(f'    CAMERA_MODE = "side_by_side"')
            print(f"    STEREO_CAMERA_ID = {idx}")
            print(f"    SIDE_BY_SIDE_WIDTH = {rec_w}")
            print(f"    SIDE_BY_SIDE_HEIGHT = {rec_h}")
        elif len(found) >= 2:
            print(f'    CAMERA_MODE = "dual"')
            print(f"    CAMERA_LEFT_ID = {found[-2][0]}")
            print(f"    CAMERA_RIGHT_ID = {found[-1][0]}")
        else:
            print("    Hanya 1 kamera standar terdeteksi (kemungkinan webcam bawaan laptop).")
            print("    Colokkan stereo camera lab lalu jalankan ulang script ini.")
    print("=" * 68)
    return found


def live_preview(args):
    print("\nMembuka live preview stereo camera...")
    print("  [S] : Uji tukar Kiri <-> Kanan (swap)")
    print("  [Q] atau [ESC] : Keluar\n")

    fps_counter = FPSCounter()
    with create_camera_from_args(args) as cam:
        while True:
            ret, left, right = cam.read()
            if not ret:
                print("Gagal membaca frame dari stereo camera.")
                break

            fps = fps_counter.tick()
            disp_l = left.copy()
            disp_r = right.copy()
            h, w = disp_l.shape[:2]

            cv2.putText(
                disp_l,
                f"LEFT ({w}x{h}) {'[SWAPPED]' if cam.swap_lr else ''}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                disp_r,
                f"RIGHT ({w}x{h})",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            combined = np.hstack([disp_l, disp_r])
            draw_fps(combined, fps, position="top_right")
            show_window("Stereo Camera Check - [S] Swap | [Q] Quit", combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("s"), ord("S")):
                cam.swap_lr = not cam.swap_lr
                print(f"SWAP_LEFT_RIGHT = {cam.swap_lr}")

    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Cek dan preview stereo camera lab.")
    parser.add_argument(
        "--max-id",
        type=int,
        default=6,
        help="Batas atas index kamera yang dipindai (default: 6).",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Buka jendela live preview stereo setelah pemindaian.",
    )
    add_camera_args(parser)
    args = parser.parse_args()

    probe_cameras(max_index=args.max_id)
    if args.preview:
        live_preview(args)


if __name__ == "__main__":
    main()
