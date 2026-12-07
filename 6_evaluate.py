import argparse
import json
from pathlib import Path
import cv2
import numpy as np

import config


def ask_float_optional(prompt: str) -> float | None:
    raw = input(prompt).strip()
    if not raw:
        return None
    try:
        return float(raw.replace(",", "."))
    except ValueError:
        print("  [!] Input bukan angka valid, dilewati.")
        return None


def draw_evaluation_chart(rows: list[dict], out_path: Path) -> None:

    n = len(rows)
    if n == 0:
        return

    chart_w = max(760, 220 * n + 140)
    chart_h = 460
    canvas = np.full((chart_h, chart_w, 3), 250, dtype=np.uint8)

    margin_l = 80
    margin_r = 40
    margin_t = 75
    margin_b = 95
    plot_w = chart_w - margin_l - margin_r
    plot_h = chart_h - margin_t - margin_b


    cv2.putText(
        canvas,
        "Evaluasi Pengukuran Stereo Camera vs Ukuran Asli (cm)",
        (margin_l, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )


    cv2.rectangle(canvas, (margin_l, 48), (margin_l + 18, 62), (180, 120, 40), -1)
    cv2.putText(
        canvas, "Ukuran Asli (Manual)", (margin_l + 25, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 40, 40), 1, cv2.LINE_AA
    )
    cv2.rectangle(canvas, (margin_l + 215, 48), (margin_l + 233, 62), (60, 175, 75), -1)
    cv2.putText(
        canvas, "Hasil Stereo Program", (margin_l + 240, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 40, 40), 1, cv2.LINE_AA
    )

    max_val = max(max(r["gt_cm"], r["meas_cm"]) for r in rows) * 1.18
    max_val = max(max_val, 10.0)


    y_bottom = margin_t + plot_h
    for i in range(6):
        frac = i / 5.0
        y = int(y_bottom - frac * plot_h)
        val = frac * max_val
        cv2.line(canvas, (margin_l, y), (chart_w - margin_r, y), (220, 220, 220), 1)
        cv2.putText(
            canvas,
            f"{val:.0f}",
            (margin_l - 48, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )

    cv2.line(canvas, (margin_l, margin_t), (margin_l, y_bottom), (60, 60, 60), 2)
    cv2.line(canvas, (margin_l, y_bottom), (chart_w - margin_r, y_bottom), (60, 60, 60), 2)

    group_w = plot_w / n
    bar_w = int(min(55, group_w * 0.28))

    for i, r in enumerate(rows):
        cx = int(margin_l + (i + 0.5) * group_w)
        h_gt = int((r["gt_cm"] / max_val) * plot_h)
        h_ms = int((r["meas_cm"] / max_val) * plot_h)


        x1_gt = cx - bar_w - 4
        cv2.rectangle(canvas, (x1_gt, y_bottom - h_gt), (x1_gt + bar_w, y_bottom), (180, 120, 40), -1)
        cv2.putText(
            canvas,
            f"{r['gt_cm']:.1f}",
            (x1_gt, y_bottom - h_gt - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (130, 80, 20),
            1,
            cv2.LINE_AA,
        )


        x1_ms = cx + 4
        cv2.rectangle(canvas, (x1_ms, y_bottom - h_ms), (x1_ms + bar_w, y_bottom), (60, 175, 75), -1)
        cv2.putText(
            canvas,
            f"{r['meas_cm']:.1f}",
            (x1_ms, y_bottom - h_ms - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (30, 120, 45),
            1,
            cv2.LINE_AA,
        )


        label = r["label"]
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(
            canvas,
            label,
            (cx - tw // 2, y_bottom + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
        err_lbl = f"Err: {r['rel_err_pct']:.2f}%"
        (ew, _), _ = cv2.getTextSize(err_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(
            canvas,
            err_lbl,
            (cx - ew // 2, y_bottom + 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (0, 70, 200),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def evaluate(summary_path: Path, gt_map: dict, out_dir: Path):
    if not summary_path.exists():
        raise FileNotFoundError(
            f"File ringkasan pengukuran tidak ditemukan: {summary_path}\n"
            "Jalankan `python 5_measure_video.py --video <path_video>` terlebih dahulu."
        )

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    meas = summary["measurements"]
    items = [
        ("subject_height_cm", "Tinggi Subjek"),
        ("object_width_cm", "Lebar Objek"),
        ("object_height_cm", "Tinggi Objek"),
        ("object_length_cm", "Panjang Objek"),
    ]

    rows = []
    for key, label in items:
        stat = meas.get(key, {})
        val_med = stat.get("median_cm")
        gt_val = gt_map.get(key)
        if val_med is None or gt_val is None or gt_val <= 0:
            continue

        abs_err = abs(val_med - gt_val)
        rel_err = (abs_err / gt_val) * 100.0
        acc = max(0.0, 100.0 - rel_err)
        rows.append(
            {
                "key": key,
                "label": label,
                "gt_cm": float(gt_val),
                "meas_cm": float(val_med),
                "mean_cm": float(stat.get("mean_cm", val_med)),
                "std_cm": float(stat.get("std_cm", 0.0)),
                "abs_err_cm": round(abs_err, 2),
                "rel_err_pct": round(rel_err, 2),
                "accuracy_pct": round(acc, 2),
            }
        )

    if not rows:
        print("Tidak ada dimensi yang dapat dievaluasi (pastikan ground truth & hasil pengukuran terisi).")
        return []

    mean_err = float(np.mean([r["rel_err_pct"] for r in rows]))
    mean_acc = float(np.mean([r["accuracy_pct"] for r in rows]))

    print("\n" + "=" * 86)
    print("  EVALUASI HASIL PENGUKURAN STEREO CAMERA VS UKURAN ASLI")
    print("=" * 86)
    print(
        f"  {'Dimensi':<18} | {'Asli (cm)':>10} | {'Program (cm)':>12} | "
        f"{'Std (cm)':>8} | {'Error (cm)':>10} | {'Error (%)':>9} | {'Akurasi':>8}"
    )
    print("-" * 86)
    for r in rows:
        print(
            f"  {r['label']:<18} | {r['gt_cm']:>10.2f} | {r['meas_cm']:>12.2f} | "
            f"{r['std_cm']:>8.2f} | {r['abs_err_cm']:>10.2f} | "
            f"{r['rel_err_pct']:>8.2f}% | {r['accuracy_pct']:>7.2f}%"
        )
    print("-" * 86)
    print(f"  Rata-rata Error Relatif : {mean_err:.2f}%")
    print(f"  Rata-rata Akurasi       : {mean_acc:.2f}%")
    print("=" * 86)


    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "evaluation_report.md"
    chart_path = out_dir / "evaluation_chart.png"

    md_lines = [
        "## Tabel Evaluasi Pengukuran Stereo Camera",
        "",
        f"- **Video**: `{summary.get('video', '-')}`",
        f"- **Focal Length ($f$)**: `{summary.get('focal_length_px', '-')} px`",
        f"- **Baseline ($B$)**: `{summary.get('baseline_cm', '-')} cm`",
        f"- **Total Frame Diproses**: `{summary.get('frames_processed', '-')}`",
        "",
        "| Dimensi | Ukuran Asli (cm) | Hasil Program - Median (cm) | Mean ± Std (cm) | Error Absolut (cm) | Error Relatif (%) | Akurasi (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['label']} | {r['gt_cm']:.2f} | {r['meas_cm']:.2f} | "
            f"{r['mean_cm']:.2f} ± {r['std_cm']:.2f} | {r['abs_err_cm']:.2f} | "
            f"{r['rel_err_pct']:.2f}% | {r['accuracy_pct']:.2f}% |"
        )
    md_lines.extend(
        [
            "",
            f"**Rata-rata Error Relatif:** `{mean_err:.2f}%` | **Rata-rata Akurasi:** `{mean_acc:.2f}%`",
            "",
        ]
    )
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    draw_evaluation_chart(rows, chart_path)
    print(f"  Laporan Markdown tersimpan : {md_path}")
    print(f"  Grafik evaluasi tersimpan  : {chart_path}")
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Bandingkan hasil pengukuran program dengan ukuran asli (manual)."
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=config.OUTPUT_DIR / "measurement_summary.json",
        help="Path file JSON ringkasan hasil Script 5.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUTPUT_DIR,
        help="Folder penyimpanan laporan evaluasi & grafik.",
    )
    parser.add_argument(
        "--gt-subject-height",
        type=float,
        default=None,
        help="Tinggi asli subjek (cm).",
    )
    parser.add_argument(
        "--gt-object-width",
        type=float,
        default=None,
        help="Lebar asli objek yang dipegang (cm).",
    )
    parser.add_argument(
        "--gt-object-height",
        type=float,
        default=None,
        help="Tinggi asli objek yang dipegang (cm).",
    )
    parser.add_argument(
        "--gt-object-length",
        type=float,
        default=None,
        help="Panjang/kedalaman asli objek yang dipegang (cm, opsional).",
    )
    args = parser.parse_args()

    gt_map = {
        "subject_height_cm": args.gt_subject_height,
        "object_width_cm": args.gt_object_width,
        "object_height_cm": args.gt_object_height,
        "object_length_cm": args.gt_object_length,
    }


    if all(v is None for v in gt_map.values()):
        print("Masukkan ukuran asli (diukur manual dengan meteran/penggaris, tekan ENTER untuk lewati):")
        gt_map["subject_height_cm"] = ask_float_optional("  Tinggi asli subjek (cm)         : ")
        gt_map["object_width_cm"] = ask_float_optional("  Lebar asli objek (cm)           : ")
        gt_map["object_height_cm"] = ask_float_optional("  Tinggi asli objek (cm)          : ")
        gt_map["object_length_cm"] = ask_float_optional("  Panjang/kedalaman objek (cm)    : ")

    evaluate(args.summary, gt_map, args.output_dir)


if __name__ == "__main__":
    main()
