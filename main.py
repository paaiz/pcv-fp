import subprocess
import sys
from pathlib import Path

import config

BASE_DIR = Path(__file__).resolve().parent
PY = sys.executable


def count_calib_pairs() -> int:
    if not config.CALIB_IMG_LEFT_DIR.exists() or not config.CALIB_IMG_RIGHT_DIR.exists():
        return 0
    n_l = len(list(config.CALIB_IMG_LEFT_DIR.glob("*.png")))
    n_r = len(list(config.CALIB_IMG_RIGHT_DIR.glob("*.png")))
    return min(n_l, n_r)


def default_video_path() -> Path:
    return config.VIDEO_DIR / "stereo_recording.mp4"


def run_script(script_name: str, extra_args: list[str] | None = None) -> bool:
    cmd = [PY, str(BASE_DIR / script_name)]
    if extra_args:
        cmd.extend(extra_args)
    print(f"\n>>> Menjalankan: {' '.join(cmd)}\n")
    res = subprocess.run(cmd, cwd=str(BASE_DIR))
    if res.returncode != 0:
        print(f"\n[!] {script_name} selesai dengan kode error {res.returncode}.")
        return False
    return True


def print_status_menu():
    n_pairs = count_calib_pairs()
    has_calib = config.CALIB_OUTPUT_PATH.exists()
    has_rect = (config.OUTPUT_DIR / "rectification_comparison.png").exists()
    vid_path = default_video_path()
    has_video = vid_path.exists()
    has_meas = (config.OUTPUT_DIR / "measurement_summary.json").exists()
    has_eval = (config.OUTPUT_DIR / "evaluation_report.md").exists()

    def mark(ok: bool) -> str:
        return "[OK]" if ok else "[  ]"

    print("\n" + "=" * 68)
    print("  PROYEK 2 PCV — PENGUKURAN SUBJEK & OBJEK STEREO CAMERA")
    print("=" * 68)
    print(
        f"  Kamera di config.py : mode={config.CAMERA_MODE} | "
        f"chessboard={config.CHESSBOARD_COLS}x{config.CHESSBOARD_ROWS} ({config.SQUARE_SIZE_CM} cm)"
    )
    print("-" * 68)
    print("  [A]  JALANKAN SEMUA BERURUTAN (Mode Wizard: Langkah 1 -> 6)")
    print("-" * 68)
    print(f"  [0]       Cek & Preview Stereo Camera (saat pertama colok)")
    print(f"  [1] {mark(n_pairs >= config.MIN_CALIB_PAIRS)} Ambil Foto Chessboard ({n_pairs} pasang tersimpan)")
    print(f"  [2] {mark(has_calib)} Kalibrasi Monokular & Stereo -> YAML")
    print(f"  [3] {mark(has_rect)} Verifikasi Rectification (Garis Epipolar)")
    print(f"  [4] {mark(has_video)} Rekam Video Stereo (berdiri memegang objek)")
    print(f"  [5] {mark(has_meas)} Ukur Subjek & Objek dari Video (Disparity + cm)")
    print(f"  [6] {mark(has_eval)} Evaluasi vs Ukuran Asli (Tabel & Grafik)")
    print("-" * 68)
    print("  [Q]       Keluar")
    print("=" * 68)


def ask_video_path() -> Path:
    default_v = default_video_path()
    if default_v.exists():
        ans = input(f"Path video [Enter = {default_v.name}]: ").strip()
        return Path(ans) if ans else default_v
    ans = input("Masukkan path file video stereo (.mp4): ").strip()
    return Path(ans) if ans else default_v


def run_wizard():
    print("\n=== MODE WIZARD: MENJALANKAN SELURUH TAHAP SECARA BERURUTAN ===")
    print("Tip: Jika suatu tahap sudah pernah selesai, Anda bisa pilih lewati.\n")


    n_pairs = count_calib_pairs()
    do_cap = True
    if n_pairs >= config.MIN_CALIB_PAIRS:
        ans = input(
            f"Sudah ada {n_pairs} pasang foto chessboard. Ambil ulang? [y/N]: "
        ).strip().lower()
        do_cap = ans == "y"
    if do_cap:
        if not run_script("1_capture_calibration.py", ["--target", "25"]):
            return


    do_cal = True
    if config.CALIB_OUTPUT_PATH.exists():
        ans = input("File kalibrasi sudah ada. Kalibrasi ulang? [y/N]: ").strip().lower()
        do_cal = ans == "y"
    if do_cal:
        if not run_script("2_stereo_calibration.py"):
            return


    if not run_script("3_verify_rectification.py"):
        return


    vid_path = default_video_path()
    do_rec = True
    if vid_path.exists():
        ans = input(
            f"Video '{vid_path.name}' sudah ada. Rekam video baru? [y/N]: "
        ).strip().lower()
        do_rec = ans == "y"
    if do_rec:
        if not run_script(
            "4_record_video.py",
            ["--output", str(vid_path), "--countdown", "5", "--duration", "12"],
        ):
            return


    if not vid_path.exists():
        print(f"[!] Video tidak ditemukan di {vid_path}.")
        return
    if not run_script("5_measure_video.py", ["--video", str(vid_path)]):
        return


    run_script("6_evaluate.py")
    print("\n=== SELESAI! Semua output tersimpan di folder `output/` ===")


def main():
    while True:
        print_status_menu()
        choice = input("Pilih menu [A / 0-6 / Q]: ").strip().upper()

        if choice == "Q":
            print("Sampai jumpa!")
            break
        elif choice == "A":
            run_wizard()
        elif choice == "0":
            ans = input("Buka live preview juga? [Y/n]: ").strip().lower()
            args = [] if ans == "n" else ["--preview"]
            run_script("0_check_camera.py", args)
        elif choice == "1":
            run_script("1_capture_calibration.py", ["--target", "25"])
        elif choice == "2":
            run_script("2_stereo_calibration.py")
        elif choice == "3":
            run_script("3_verify_rectification.py")
        elif choice == "4":
            vid = default_video_path()
            run_script(
                "4_record_video.py",
                ["--output", str(vid), "--countdown", "5", "--duration", "12"],
            )
        elif choice == "5":
            vid = ask_video_path()
            if not vid.exists():
                print(f"[!] File video tidak ditemukan: {vid}")
                continue
            run_script("5_measure_video.py", ["--video", str(vid)])
        elif choice == "6":
            run_script("6_evaluate.py")
        else:
            print("[!] Pilihan tidak dikenal. Masukkan A, 0-6, atau Q.")


if __name__ == "__main__":
    main()
