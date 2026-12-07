import argparse
from pathlib import Path
import cv2
import numpy as np

import config
from utils.stereo_camera import (
    FPSCounter,
    StereoVideoReader,
    add_camera_args,
    create_camera_from_args,
    draw_fps,
    show_window,
)
from utils.stereo_math import (
    StereoRectifier,
    draw_epipolar_lines,
    evaluate_epipolar_alignment,
    load_calibration_yaml,
)


def make_before_after_figure(
    raw_left: np.ndarray,
    raw_right: np.ndarray,
    rect_left: np.ndarray,
    rect_right: np.ndarray,
    chessboard_size: tuple[int, int] | None = None,
    num_lines: int = 14,
):

    eval_raw = evaluate_epipolar_alignment(raw_left, raw_right, chessboard_size)
    eval_rect = evaluate_epipolar_alignment(rect_left, rect_right, chessboard_size)

    top = draw_epipolar_lines(raw_left, raw_right, num_lines=num_lines, show_labels=False)
    bottom = draw_epipolar_lines(rect_left, rect_right, num_lines=num_lines, show_labels=False)


    w_single = rect_left.shape[1]
    n_draw = min(12, len(eval_rect["pts_left"]))
    if n_draw > 0:
        idxs = np.linspace(0, len(eval_rect["pts_left"]) - 1, n_draw, dtype=int)
        for idx in idxs:
            pl = tuple(np.round(eval_rect["pts_left"][idx]).astype(int))
            pr = tuple(np.round(eval_rect["pts_right"][idx]).astype(int))
            pr_shift = (pr[0] + w_single, pr[1])
            cv2.circle(bottom, pl, 4, (0, 0, 255), -1)
            cv2.circle(bottom, pr_shift, 4, (0, 0, 255), -1)
            cv2.line(bottom, pl, pr_shift, (255, 255, 255), 1, cv2.LINE_AA)

    raw_err_str = (
        f"{eval_raw['mean_dy_px']:.2f} px"
        if np.isfinite(eval_raw["mean_dy_px"])
        else "N/A"
    )
    rect_err_str = (
        f"{eval_rect['mean_dy_px']:.2f} px (max {eval_rect['max_dy_px']:.2f} px)"
        if np.isfinite(eval_rect["mean_dy_px"])
        else "N/A"
    )

    cv2.rectangle(top, (0, 0), (top.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(
        top,
        f"SEBELUM RECTIFICATION | Mean |y_L - y_R| = {raw_err_str} ({eval_raw['method']})",
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 120, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.rectangle(bottom, (0, 0), (bottom.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(
        bottom,
        f"SESUDAH RECTIFICATION | Mean |y_L - y_R| = {rect_err_str} ({eval_rect['method']})",
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    comparison = np.vstack([top, bottom])
    return comparison, eval_raw, eval_rect


def verify_on_image_pair(calib: dict, rectifier: StereoRectifier, args):
    left_files = sorted(config.CALIB_IMG_LEFT_DIR.glob("*.png"))
    right_files = sorted(config.CALIB_IMG_RIGHT_DIR.glob("*.png"))
    if not left_files or not right_files:
        raise FileNotFoundError(
            "Tidak ada pasangan gambar di data/calibration_images/. "
            "Gunakan --video atau --live, atau ambil gambar kalibrasi dulu."
        )

    idx = min(args.pair_index, min(len(left_files), len(right_files)) - 1)
    raw_l = cv2.imread(str(left_files[idx]))
    raw_r = cv2.imread(str(right_files[idx]))
    rect_l, rect_r = rectifier.rectify(raw_l, raw_r)

    cb_size = (
        calib.get("chessboard_cols", config.CHESSBOARD_COLS),
        calib.get("chessboard_rows", config.CHESSBOARD_ROWS),
    )
    comp, eval_raw, eval_rect = make_before_after_figure(
        raw_l, raw_r, rect_l, rect_r, chessboard_size=cb_size
    )

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.OUTPUT_DIR / "rectification_comparison.png"
    cv2.imwrite(str(out_path), comp)

    epipolar_only = draw_epipolar_lines(rect_l, rect_r, num_lines=16)
    out_epi = config.OUTPUT_DIR / "rectification_epipolar.png"
    cv2.imwrite(str(out_epi), epipolar_only)

    print("=" * 68)
    print("  HASIL VERIFIKASI RECTIFICATION")
    print("=" * 68)
    print(f"  Pasangan gambar          : {left_files[idx].name} & {right_files[idx].name}")
    print(f"  Metode evaluasi          : {eval_rect['method']} ({eval_rect['num_matches']} titik)")
    print(f"  Error sebelum rectify    : {eval_raw['mean_dy_px']:.3f} px")
    print(f"  Error sesudah rectify    : {eval_rect['mean_dy_px']:.3f} px (max {eval_rect['max_dy_px']:.3f} px)")
    print(f"  Bukti visual tersimpan   : {out_path}")
    print(f"  Gambar epipolar          : {out_epi}")
    print("=" * 68)

    if not args.no_gui:

        disp = comp
        if disp.shape[0] > 800:
            scale = 800.0 / disp.shape[0]
            disp = cv2.resize(disp, None, fx=scale, fy=scale)
        cv2.imshow("Verifikasi Rectification (Tekan sembarang tombol untuk keluar)", disp)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def verify_on_video(calib: dict, rectifier: StereoRectifier, args):
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_video_path = config.OUTPUT_DIR / "rectified_epipolar_video.mp4"
    out_img_path = config.OUTPUT_DIR / "rectification_comparison.png"

    with StereoVideoReader(args.video, args.right_video, swap_lr=args.swap) as reader:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        cw, ch = rectifier.calib_size
        writer = cv2.VideoWriter(str(out_video_path), fourcc, reader.fps, (cw * 2, ch))

        frame_idx = 0
        saved_comp = False
        dy_list = []
        fps_counter = FPSCounter()

        while True:
            ret, raw_l, raw_r = reader.read()
            if not ret:
                break

            fps = fps_counter.tick()
            rect_l, rect_r = rectifier.rectify(raw_l, raw_r)
            epi = draw_epipolar_lines(rect_l, rect_r, num_lines=16)
            writer.write(epi)

            if frame_idx % 15 == 0:
                ev = evaluate_epipolar_alignment(rect_l, rect_r)
                if np.isfinite(ev["mean_dy_px"]):
                    dy_list.append(ev["mean_dy_px"])

            if not saved_comp and frame_idx == min(15, max(0, reader.frame_count // 3)):
                comp, _, _ = make_before_after_figure(raw_l, raw_r, rect_l, rect_r)
                cv2.imwrite(str(out_img_path), comp)
                saved_comp = True

            if not args.no_gui:
                epi_show = draw_fps(epi.copy(), fps, position="top_right")
                show_window("Rectification Video - [Q] Keluar", epi_show)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break

            frame_idx += 1

        writer.release()

    if not args.no_gui:
        cv2.destroyAllWindows()

    mean_dy = float(np.mean(dy_list)) if dy_list else float("nan")
    print("=" * 68)
    print("  VERIFIKASI RECTIFICATION PADA VIDEO SELESAI")
    print(f"  Total frame diproses     : {frame_idx}")
    print(f"  Rata-rata error epipolar : {mean_dy:.3f} px")
    print(f"  Video epipolar tersimpan : {out_video_path}")
    print(f"  Gambar perbandingan      : {out_img_path}")
    print("=" * 68)


def verify_live(calib: dict, rectifier: StereoRectifier, args):
    print("Live Rectification Preview: [S] Simpan bukti perbandingan | [Q] Keluar")
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fps_counter = FPSCounter()
    with create_camera_from_args(args) as cam:
        while True:
            ret, raw_l, raw_r = cam.read()
            if not ret:
                break
            fps = fps_counter.tick()
            rect_l, rect_r = rectifier.rectify(raw_l, raw_r)
            epi = draw_epipolar_lines(rect_l, rect_r, num_lines=16)
            draw_fps(epi, fps, position="top_right")
            show_window("Live Rectified Stereo - [S] Save | [Q] Quit", epi)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("s"), ord("S")):
                comp, _, ev_rect = make_before_after_figure(raw_l, raw_r, rect_l, rect_r)
                out_path = config.OUTPUT_DIR / "rectification_comparison.png"
                cv2.imwrite(str(out_path), comp)
                print(
                    f"[+] Tersimpan {out_path} | Mean |y_L - y_R| = {ev_rect['mean_dy_px']:.3f} px"
                )

    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Verifikasi stereo rectification dengan garis epipolar horizontal."
    )
    parser.add_argument(
        "--calib",
        type=Path,
        default=config.CALIB_OUTPUT_PATH,
        help="Path file YAML kalibrasi stereo.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Path video stereo side-by-side (atau video kiri jika --right-video diisi).",
    )
    parser.add_argument(
        "--right-video",
        type=Path,
        default=None,
        help="Path video kanan (opsional, jika video disimpan terpisah).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Jalankan verifikasi secara live dari stereo camera.",
    )
    parser.add_argument(
        "--pair-index",
        type=int,
        default=0,
        help="Index pasangan gambar kalibrasi untuk diverifikasi (default: 0).",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Simpan output tanpa membuka jendela GUI.",
    )
    add_camera_args(parser)
    args = parser.parse_args()

    calib = load_calibration_yaml(args.calib)
    rectifier = StereoRectifier(calib)

    if args.live:
        verify_live(calib, rectifier, args)
    elif args.video is not None:
        verify_on_video(calib, rectifier, args)
    else:
        verify_on_image_pair(calib, rectifier, args)


if __name__ == "__main__":
    main()
