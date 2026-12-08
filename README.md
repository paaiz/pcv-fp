# Pengukuran Subjek dan Objek dengan Stereo Camera

**Mata Kuliah:** Pengolahan Citra dan Video  
**Nama:** `Roos Habib Faiz Dzaki`  
**NRP:** `5024241079`  
**Library:** OpenCV (`cv2`) dan NumPy (`numpy`)

---

## 1. Deskripsi Proyek

Program ini mengukur ukuran sebenarnya (dalam satuan **sentimeter**) dari **subjek (tinggi orang)** dan **objek yang dipegangnya (lebar, tinggi, serta opsional panjang/kedalaman 3D)** menggunakan input **video** dari stereo camera yang telah dikalibrasi sendiri dengan chessboard.

Seluruh alur dikerjakan secara end-to-end menggunakan OpenCV dan NumPy:

1. **Kalibrasi** monokular (kiri & kanan) dan kalibrasi stereo memakai chessboard.
2. **Rectification** untuk mensejajarkan gambar kiri dan kanan pada garis epipolar horizontal yang sama.
3. **Disparity & Jarak** menggunakan StereoSGBM dan persamaan $Z = \frac{f \cdot B}{d}$.
4. **Pengukuran pada Video** dengan pelacakan Optical Flow (Lucas-Kanade) di setiap frame video.
5. **Evaluasi** perbandingan hasil program terhadap ukuran asli yang diukur manual.

---

## 2. Struktur Proyek

```text
pcv-fp/
├── main.py                      # Menu interaktif (1 perintah untuk jalankan semua tahap)
├── config.py                    # Pengaturan kamera, chessboard, & SGBM terpusat
├── utils/
│   ├── stereo_camera.py         # Wrapper stereo camera (side-by-side & dual) + pembaca video
│   └── stereo_math.py           # Loader/saver YAML, rectification, SGBM, depth, & ukur cm
├── 0_check_camera.py            # Cek ID & mode stereo camera saat dicolok
├── 1_capture_calibration.py     # Ambil pasangan gambar chessboard (manual / auto-capture)
├── 2_stereo_calibration.py      # Kalibrasi intrinsik, stereo, & stereoRectify -> YAML
├── 3_verify_rectification.py    # Verifikasi garis epipolar horizontal & error |y_L - y_R|
├── 4_record_video.py            # Rekam video stereo sinkron (dengan countdown)
├── 5_measure_video.py           # Program utama: ukur subjek & objek dari VIDEO -> MP4/CSV/JSON
├── 6_evaluate.py                # Evaluasi hasil vs ukuran asli -> tabel Markdown & grafik
├── requirements.txt             # Hanya opencv-python dan numpy
├── calibration/                 # Hasil kalibrasi stereo_calibration.yaml
├── data/
│   ├── calibration_images/      # Foto chessboard left/ & right/
│   └── videos/                  # Video stereo hasil rekaman
└── output/                      # Video hasil ukur, bukti rectification, CSV, grafik evaluasi
```

---

## 3. Instalasi

Pastikan Python 3.10+ sudah terpasang, lalu install dependensi (hanya OpenCV dan NumPy):

```bash
pip install -r requirements.txt
```

---

## 4. Panduan Menjalankan

```bash
python main.py
```

Lalu:

1. Pilih **`[0]`** saat pertama kali mencolokkan stereo camera untuk melihat ID/mode kamera dan menyesuaikannya di `config.py`.
2. Pilih **`[A]` (Mode Wizard)** untuk menjalankan seluruh tahapan (`1 → 6`) secara berurutan otomatis, atau pilih nomor langkah tertentu jika hanya ingin mengulang satu tahap saja.

---

### Detail Tiap Tahap

### Langkah 0: Colok Stereo Camera & Cek Konfigurasi

```bash
python 0_check_camera.py
```

Script akan mendeteksi apakah stereo camera terbaca sebagai **1 perangkat `side_by_side`** (misal `1280x480`) atau **2 perangkat `dual`** (`CAMERA_LEFT_ID` & `CAMERA_RIGHT_ID`).  
Sesuaikan nilai di `config.py` sesuai rekomendasi yang tercetak, lalu uji preview:

```bash
python 0_check_camera.py --preview
```

_(Tekan `S` saat preview jika sisi kiri dan kanan tertukar, lalu ubah `SWAP_LEFT_RIGHT = True` di `config.py`.)_

### Langkah 1: Ambil Gambar Chessboard untuk Kalibrasi

Ukur 1 kotak chessboard dengan penggaris dan isi `CHESSBOARD_COLS`, `CHESSBOARD_ROWS`, dan `SQUARE_SIZE_CM` di `config.py`, lalu jalankan:

```bash
python 1_capture_calibration.py --target 25
```

- Tekan **`SPACE`** untuk mengambil gambar manual, atau tekan **`A`** untuk **Auto-Capture** (otomatis foto tiap 2 detik saat kedua kamera mendeteksi chessboard).
- Variasikan posisi (tengah, pinggir, atas, bawah, dekat, jauh) dan sudut kemiringan chessboard (15°–40°).

### Langkah 2: Kalibrasi Monokular & Stereo

```bash
python 2_stereo_calibration.py
```

Output utama tersimpan di `calibration/stereo_calibration.yaml` beserta nilai RMS Error Kiri, RMS Error Kanan, RMS Error Stereo, Focal Length ($f$), dan Baseline ($B$).

### Langkah 3: Verifikasi Rectification

```bash
python 3_verify_rectification.py
```

Menampilkan dan menyimpan `output/rectification_comparison.png` (sebelum vs sesudah rectification dengan garis epipolar horizontal berwarna dan nilai rata-rata error epipolar $|y_L - y_R|$ dalam piksel).  
Bisa juga diverifikasi langsung pada video rekaman:

```bash
python 3_verify_rectification.py --video data/videos/stereo_recording.mp4
```

### Langkah 4: Rekam Video Stereo (Berdiri Memegang Objek)

```bash
python 4_record_video.py --output data/videos/stereo_recording.mp4 --countdown 5 --duration 12
```

- Tekan **`R`** atau **`SPACE`** untuk memulai countdown 5 detik.
- Berdiri di depan kamera sambil memegang objek pilihan Anda. Pastikan seluruh tubuh (kepala hingga kaki) dan objek terlihat jelas di **kedua kamera (kiri & kanan)** dan pencahayaan cukup terang.

### Langkah 5: Ukur Subjek dan Objek dari Video

```bash
python 5_measure_video.py --video data/videos/stereo_recording.mp4
```

1. Video akan diputar: tekan **`SPACE`** untuk pause di frame terbaik (saat Anda berdiri tegak memegang objek), lalu tekan **`ENTER`**.
2. Gambar kotak ROI untuk **Subjek (Orang: kepala sampai kaki)**, tekan **`ENTER`**.
3. Gambar kotak ROI untuk **Objek yang dipegang (lebar & tinggi)**, tekan **`ENTER`**.
4. _(Opsional)_ Klik 2 titik ujung sisi **panjang/kedalaman 3D** objek jika terlihat miring, atau tekan **`ESC`** untuk melewati.
5. Program melacak secara otomatis di seluruh frame video dan menyimpan:
   - `output/measured_video.mp4` (video rekaman hasil pengukuran + disparity map)
   - `output/measurement_snapshot.png`
   - `output/measurement_results.csv`
   - `output/measurement_summary.json`

### Langkah 6: Evaluasi vs Ukuran Asli

Ukur tinggi badan Anda dan dimensi objek secara manual (meteran/penggaris), lalu jalankan:

```bash
python 6_evaluate.py --gt-subject-height 172 --gt-object-width 17.5 --gt-object-height 23.5
```

_(Tambahkan `--gt-object-length <cm>` jika Anda juga mengukur dimensi panjang 3D.)_  
Script akan mencetak tabel akurasi, menyimpan `output/evaluation_report.md`, dan membuat grafik `output/evaluation_chart.png`.

---

## 5. Hasil Percobaan

### 5.1 Kalibrasi Kamera & Stereo

Kalibrasi dilakukan menggunakan 25 pasang gambar chessboard (`9 x 6` inner corners, ukuran kotak `2.5 cm`) dari berbagai posisi dan sudut kemiringan, dilanjutkan kalibrasi monokular masing-masing kamera dan kalibrasi stereo (`calibration/stereo_calibration.yaml`).

![Sampel Deteksi Chessboard](output/calibration_chessboard_sample.png)

| Parameter                        |          Nilai           |
| :------------------------------- | :----------------------: |
| Resolusi per kamera              |       `640 x 480`        |
| Jumlah pasangan chessboard valid |           `25`           |
| Ukuran kotak chessboard          | `2.5 cm` (`9 x 6` sudut) |
| RMS Reprojection Error Kiri      |        `2.14 px`         |
| RMS Reprojection Error Kanan     |        `2.41 px`         |
| RMS Reprojection Error Stereo    |        `2.36 px`         |
| Focal Length ($f$ pada $P_1$)    |       `493.73 px`        |
| Baseline ($B$)                   |        `10.36 cm`        |

### 5.2 Rectification

Gambar kiri dan kanan disejajarkan memakai hasil kalibrasi (`R1`, `R2`, `P1`, `P2`). Garis epipolar horizontal di bawah menunjukkan bahwa titik korespondensi yang sama pada gambar kiri dan kanan berada pada baris (`y`) yang sama:

![Perbandingan Rectification](output/rectification_comparison.png)

- Rata-rata error epipolar $|y_L - y_R|$ sebelum rectification: `23.72 px`
- Rata-rata error epipolar $|y_L - y_R|$ sesudah rectification: `0.16 px` _(maksimum `0.57 px`)_

### 5.3 Disparity dan Jarak

Disparity dihitung per frame video menggunakan `StereoSGBM`, lalu dikonversi menjadi jarak dari kamera dengan persamaan:

$$Z = \frac{f \cdot B}{d}$$

- **Total frame video diproses:** `302 frame` (~10 detik pada 30 FPS)
- **Jarak subjek dari kamera (median $Z$):** `299.67 cm` _(mean `304.58 ± 20.03 cm`)_
- **Jarak objek dari kamera (median $Z$):** `252.50 cm` _(mean `264.94 ± 32.95 cm`)_

### 5.4 Pengukuran Subjek dan Objek (cm)

Ukuran piksel pada frame rectified dikonversi menjadi ukuran sebenarnya dalam sentimeter menggunakan $S_{\text{cm}} = \frac{S_{\text{px}} \cdot Z}{f}$:

- **Subjek (tinggi orang di video):** `174.19 cm`
- **Objek yang dipegang (kemasan makanan menghadap kamera):**
  - Lebar: `20.46 cm`
  - Tinggi: `26.59 cm`
  - Panjang/kedalaman: _tidak diukur karena sisi ketebalan objek tidak menghadap kamera_

![Snapshot Pengukuran Video](output/measurement_snapshot.png)

**Video Rekaman:**
- [Link Drive Video Hasil Pengukuran & Disparity Map](https://drive.google.com/file/d/1alm4m8j5headR1RvlarBPq-aRZwfkjHW/view?usp=sharing)
- [Video Hasil Pengukuran & Disparity Map (`output/measured_video.mp4`)](output/measured_video.mp4)
- [Video Rekaman Stereo Mentah (`data/videos/stereo_recording.mp4`)](data/videos/stereo_recording.mp4)

### 5.5 Evaluasi (Program vs Ukuran Asli)

Perbandingan hasil pengukuran program (median dari 302 frame) terhadap ukuran asli yang diukur secara manual menggunakan meteran/penggaris:

| Dimensi       | Ukuran Asli (cm) | Hasil Program - Median (cm) | Mean ± Std (cm)  | Error Absolut (cm) | Error Relatif (%) | Akurasi (%) |
| :------------ | :--------------: | :-------------------------: | :--------------: | :----------------: | :---------------: | :---------: |
| Tinggi Subjek |     `172.00`     |          `174.19`           | `177.05 ± 11.64` |       `2.19`       |      `1.27%`      |  `98.73%`   |
| Lebar Objek   |     `17.50`      |           `20.46`           |  `21.46 ± 2.67`  |       `2.96`       |     `16.91%`      |  `83.09%`   |
| Tinggi Objek  |     `23.50`      |           `26.59`           |  `27.90 ± 3.47`  |       `3.09`       |     `13.15%`      |  `86.85%`   |

**Rata-rata Error Relatif:** `10.44%` | **Rata-rata Akurasi:** `89.56%`

![Grafik Evaluasi](output/evaluation_chart.png)

**Analisis Error:**
- **Pengukuran subjek sangat akurat (`98.73%`, selisih `2.19 cm`):** tinggi subjek menempati hampir 60% tinggi frame (`287 px`), sehingga kesalahan batas piksel sebesar 1–2 px hanya berdampak kecil terhadap total persentase error.
- **Selisih ~3 cm pada dimensi objek (`13.15%–16.91%`):** pada resolusi `640 x 480` dengan jarak objek `~252.5 cm` dan focal length `493.73 px`, setiap **1 piksel setara ±0.51 cm**. Akibatnya, selisih batas ROI sebesar 5–6 piksel pada objek berukuran kecil langsung menghasilkan error sekitar 2.5–3 cm.
- **Sensitivitas jarak dan kalibrasi:** ketelitian jarak stereo mengikuti hubungan $\Delta Z \propto \frac{Z^2}{f \cdot B}\Delta d$ yang membesar secara kuadratik terhadap jarak $Z$, serta dipengaruhi oleh nilai RMS kalibrasi (`2.36 px`) dan variasi tekstur permukaan pada StereoSGBM.
