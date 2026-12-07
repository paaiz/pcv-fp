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


def main():
    parser = argparse.ArgumentParser(
        description="Rekam video stereo sinkron untuk pengukuran subjek dan objek."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.VIDEO_DIR / "stereo_recording.mp4",
        help="Path file video output side-by-side.",
    )
    parser.add_argument(
        "--countdown",
        type=int,
        default=5,
        help="Hitung mundur sebelum mulai rekam dalam detik (default: 5).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Durasi rekaman otomatis dalam detik (0 = berhenti manual dengan [R]/[Q]).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=config.DEFAULT_FPS,
        help="FPS video output (default: 30).",
    )
    parser.add_argument(
        "--save-split",
        action="store_true",
        help="Simpan juga versi terpisah (_left.mp4 dan _right.mp4).",
    )
    add_camera_args(parser)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("  PEREKAMAN VIDEO STEREO CAMERA")
    print(f"  File output : {args.output}")
    print(f"  Countdown   : {args.countdown} detik")
    print(
        f"  Durasi auto : {args.duration:.1f} detik"
        if args.duration > 0
        else "  Durasi auto : Manual (tekan R/SPACE untuk stop)"
    )
    print("  Tips: Pastikan seluruh tubuh (kepala sampai kaki) dan objek yang")
    print("        dipegang terlihat jelas di KEDUA kamera (kiri & kanan)!")
    print("  Kontrol: [R/SPACE] Mulai/Stop Rekam | [Q/ESC] Keluar")
    print("=" * 68)

    state = "IDLE"
    countdown_end = 0.0
    record_start = 0.0
    frame_written = 0

    writer = None
    writer_l = None
    writer_r = None

    fps_counter = FPSCounter()
    with create_camera_from_args(args) as cam:
        while True:
            ret, left, right = cam.read()
            if not ret:
                print("Gagal membaca frame dari stereo camera.")
                break

            fps = fps_counter.tick()

            combined_raw = np.hstack([left, right])
            h, w_total = combined_raw.shape[:2]
            w_single = left.shape[1]
            vis = combined_raw.copy()

            now = time.time()

            if state == "COUNTDOWN":
                remaining = countdown_end - now
                if remaining <= 0:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(args.output), fourcc, args.fps, (w_total, h)
                    )
                    if args.save_split:
                        stem = args.output.with_suffix("")
                        writer_l = cv2.VideoWriter(
                            f"{stem}_left.mp4", fourcc, args.fps, (w_single, h)
                        )
                        writer_r = cv2.VideoWriter(
                            f"{stem}_right.mp4", fourcc, args.fps, (w_single, h)
                        )
                    state = "RECORDING"
                    record_start = now
                    frame_written = 0
                    print("[REC] Perekaman dimulai...")
                else:
                    sec = int(np.ceil(remaining))
                    cv2.putText(
                        vis,
                        f"MULAI DALAM: {sec}",
                        (w_total // 2 - 170, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.6,
                        (0, 255, 255),
                        4,
                        cv2.LINE_AA,
                    )

            if state == "RECORDING":
                writer.write(combined_raw)
                if writer_l is not None:
                    writer_l.write(left)
                if writer_r is not None:
                    writer_r.write(right)
                frame_written += 1

                elapsed = now - record_start
                cv2.circle(vis, (24, 24), 10, (0, 0, 255), -1)
                dur_info = f" / {args.duration:.1f}s" if args.duration > 0 else ""
                cv2.putText(
                    vis,
                    f"REC {elapsed:.1f}s{dur_info} | Frames: {frame_written}",
                    (42, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

                if args.duration > 0 and elapsed >= args.duration:
                    print(f"[STOP] Durasi {args.duration:.1f}s tercapai.")
                    break
            elif state == "IDLE":
                cv2.rectangle(vis, (0, 0), (w_total, 40), (20, 20, 20), -1)
                cv2.putText(
                    vis,
                    "STANDBY - Tekan [R] atau [SPACE] untuk mulai rekam | [Q] Keluar",
                    (12, 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )


            cv2.line(vis, (w_single, 0), (w_single, h), (255, 255, 255), 1)
            draw_fps(vis, fps, position="top_right")
            show_window("4. Rekam Video Stereo Camera", vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("r"), ord("R"), ord(" ")):
                if state == "IDLE":
                    if args.countdown > 0:
                        state = "COUNTDOWN"
                        countdown_end = time.time() + args.countdown
                        print(f"[...] Countdown {args.countdown} detik...")
                    else:
                        state = "COUNTDOWN"
                        countdown_end = time.time()
                elif state == "RECORDING":
                    print("[STOP] Perekaman dihentikan oleh pengguna.")
                    break

    if writer is not None:
        writer.release()
    if writer_l is not None:
        writer_l.release()
    if writer_r is not None:
        writer_r.release()
    cv2.destroyAllWindows()

    if frame_written > 0:
        print("=" * 68)
        print(f"  Video stereo tersimpan : {args.output}")
        print(f"  Total frame terekam    : {frame_written}")
        print(
            f"  Langkah berikutnya     : python 5_measure_video.py --video {args.output}"
        )
        print("=" * 68)
    else:
        print("Tidak ada frame yang direkam.")


if __name__ == "__main__":
    main()
