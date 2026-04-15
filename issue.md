# Issue: Kesesuaian Implementasi QRS Detection terhadap Teori Willis J. Tompkins

## Kesimpulan

Belum sesuai.

Project ini baru mengimplementasikan sebagian pipeline preprocessing yang mirip Pan-Tompkins, tetapi belum memenuhi alur deteksi QRS menurut teori Willis J. Tompkins secara end-to-end. Gap paling besar ada pada:

- dataset yang dipakai bukan sinyal ECG kontinu mentah, melainkan beat snippet 187 sampel per baris plus label kelas;
- persamaan filter belum konsisten dengan formulasi Pan-Tompkins;
- tahap decision logic QRS masih memakai threshold statis sederhana;
- BPM dihitung dari penggabungan beat snippet, sehingga secara fisiologis tidak valid;
- belum ada evaluasi terhadap anotasi QRS referensi.

Catatan penting:

- folder `data/` sudah berisi kandidat data kontinu WFDB yang lebih cocok untuk roadmap perbaikan, yaitu `16265.hea`, `16265.dat`, dan `16265.atr`;
- jadi blocker utama di project ini bukan ketiadaan data kontinu, melainkan loader dan pipeline aplikasi yang belum memakai format tersebut.

## Temuan Teknis

### 1. Dataset tidak cocok untuk evaluasi Pan-Tompkins end-to-end

- [readDataset.py](/home/broo/Documents/ECg/readDataset.py:6) menetapkan `SIGNAL_LENGTH = 187` dan `LABEL_COLUMN_INDEX = 187`, artinya satu baris data berisi 187 sampel + 1 label.
- [readDataset.py](/home/broo/Documents/ECg/readDataset.py:35) menggabungkan banyak baris menjadi sinyal panjang dengan cara konkatenasi.
- Secara praktis ini berarti aplikasi menyambung banyak beat yang sudah dipotong sebelumnya, bukan membaca rekaman ECG kontinu dari satu pasien/lead.
- Pan-Tompkins bekerja pada stream ECG kontinu, karena adaptive threshold, RR tracking, search-back, dan BPM membutuhkan urutan waktu yang nyata.
- Inspeksi cepat pada `archive/mitbih_train.csv` menunjukkan baris pertama punya 188 kolom dan hanya sekitar 100 kolom awal yang non-zero, yang konsisten dengan beat-segment dataset, bukan rekaman kontinu.
- Sebaliknya, folder `data/` sudah memiliki record WFDB kontinu (`.hea` + `.dat`) dan anotasi (`.atr`), sehingga data lokal yang benar untuk Stage 1 sebenarnya sudah tersedia.

### 2. Persamaan low-pass filter tidak sesuai

- [Filter.py](/home/broo/Documents/ECg/Filter.py:15) memakai:
  `y[i] = x[i] - 2*x[i-6] - x[i-12] + 2*y[i-1] - y[i-2]`
- Pada Pan-Tompkins, low-pass diskrit yang umum dipakai adalah:
  `y[n] = 2y[n-1] - y[n-2] + x[n] - 2x[n-6] + x[n-12]`
- Tanda untuk komponen `x[n-12]` di kode saat ini salah.
- Akibatnya respons frekuensi low-pass yang dihasilkan tidak sama dengan filter referensi.

### 3. High-pass filter tidak sesuai formulasi Pan-Tompkins

- [Filter.py](/home/broo/Documents/ECg/Filter.py:19) mendefinisikan high-pass sebagai:
  `H(z) = (1 - z^(-32)) / (1 - z^(-1))`
- Ini bukan bentuk high-pass Pan-Tompkins yang lazim dipakai untuk pipeline band-pass 5-15 Hz.
- Akibatnya hasil `band_pass` di [gui.py](/home/broo/Documents/ECg/gui.py:21) bukan band-pass Pan-Tompkins yang sesungguhnya, walaupun nama stage-nya mengarah ke sana.

### 4. Integration window tidak mengikuti durasi teoritis

- [gui.py](/home/broo/Documents/ECg/gui.py:273) memakai `integration_window = 30` pada `sample_rate = 360 Hz`.
- Pada Pan-Tompkins, moving window integration biasanya sekitar 150 ms.
- Untuk 360 Hz, 150 ms setara sekitar 54 sampel, bukan 30 sampel.
- Window 30 hanya sekitar 83 ms, sehingga lebar kompleks QRS yang ditonjolkan akan berbeda dari teori referensi.

### 5. Tahap deteksi R-peak masih threshold statis, belum adaptive decision rule

- [gui.py](/home/broo/Documents/ECg/gui.py:34) mendeteksi puncak hanya dengan:
  `threshold = 0.4 * max(integrated)` dan jarak minimum 0.4 detik.
- Ini belum mencakup komponen inti Pan-Tompkins:
- adaptive threshold berbasis `SPKI` dan `NPKI`;
- pembaruan threshold dinamis dari sinyal dan noise peak;
- RR interval tracking;
- search-back jika beat terlewat;
- pembedaan T-wave vs QRS;
- keputusan gabungan dari sinyal terintegrasi dan filtered signal.

### 6. Lokasi R-peak belum dikoreksi terhadap delay pipeline

- Peak ditandai langsung pada index hasil moving window integration lalu diplot ke sinyal lain di [gui.py](/home/broo/Documents/ECg/gui.py:238).
- Pan-Tompkins memiliki delay total akibat low-pass, high-pass, derivative, dan moving integration.
- Tanpa kompensasi delay dan pencarian lokal di sekitar kandidat, titik yang ditandai bukan lokasi R yang sebenarnya pada raw/filtered ECG.

### 7. BPM saat ini tidak valid secara metodologis

- [gui.py](/home/broo/Documents/ECg/gui.py:60) menghitung BPM dari selisih antar peak index.
- Namun peak itu diambil dari sinyal hasil konkatenasi beat snippet pada [readDataset.py](/home/broo/Documents/ECg/readDataset.py:35).
- Karena setiap baris dataset bukan urutan waktu kontinu asli, RR interval yang dihasilkan tidak mewakili interval jantung nyata.

### 8. Test yang ada belum memverifikasi teori QRS detection

- [test_ecg.py](/home/broo/Documents/ECg/test_ecg.py:1) hanya menguji fungsi matematis sederhana seperti panjang output, zero input, dan nilai formula dasar.
- Belum ada validasi terhadap anotasi R-peak referensi, tolerance temporal, sensitivity, positive predictivity, atau detection error rate.

## Dampak terhadap Kesesuaian Teori

Kalau tolok ukurnya adalah "sesuai teori Willis J. Tompkins", maka jawabannya belum. Saat ini project lebih tepat disebut:

- demo preprocessing ECG yang terinspirasi Pan-Tompkins;
- visualisasi sinyal hasil filter;
- prototype peak picking sederhana.

Ia belum bisa disebut implementasi Pan-Tompkins/QRS detection yang faithful secara metodologi.

## Planning Perbaikan

Catatan pembagian kerja:

- semua stage di bawah ini sengaja dipecah kecil agar aman untuk junior programmer atau model AI murah;
- setiap stage punya output yang bisa direview sebelum lanjut ke stage berikutnya;
- jangan lompat ke tuning threshold sebelum data input dan filter dasar dibetulkan.

### Stage 1 - Betulkan fondasi data

Tujuan: mengganti asumsi input dari beat snippet menjadi ECG kontinu + anotasi referensi.

Tugas:

- jadikan `data/16265.hea`, `data/16265.dat`, dan `data/16265.atr` sebagai target implementasi pertama;
- buat modul loader baru untuk rekaman ECG kontinu, misalnya dari file annotation/signal asli MIT-BIH atau format CSV kontinu yang konsisten;
- pisahkan dengan jelas dua mode data: `beat_dataset_mode` untuk klasifikasi beat dan `continuous_record_mode` untuk deteksi QRS;
- buat loader anotasi R-peak referensi;
- dokumentasikan sample rate, lead yang dipakai, dan format anotasi.

Output selesai:

- aplikasi bisa membaca minimal satu record lokal dari folder `data/`;
- ada file/module loader kontinu yang tidak menggabung beat snippet secara artifisial;
- ada fungsi untuk mengambil `signal`, `sample_rate`, dan `reference_r_peaks`;
- README menjelaskan bahwa evaluasi Pan-Tompkins hanya berlaku pada mode kontinu.

Cocok untuk junior/AI murah: ya.

### Stage 2 - Koreksi preprocessing agar sesuai referensi

Tujuan: membuat low-pass, high-pass, derivative, squaring, dan moving-window integration sesuai Pan-Tompkins.

Tugas:

- perbaiki persamaan low-pass agar tanda `x[n-12]` benar;
- ganti high-pass dengan bentuk difference equation Pan-Tompkins yang benar;
- audit derivative agar jelas apakah implementasi kausal yang dipakai hanyalah versi delay-shifted dari formula referensi;
- ubah `integration_window` menjadi turunan dari `sample_rate`, default `round(0.150 * fs)`;
- simpan delay masing-masing stage agar bisa dipakai untuk alignment peak.

Output selesai:

- fungsi preprocessing punya docstring yang menyebut formula dan sumber referensi;
- unit test numerik untuk impulse/step response tersedia;
- parameter window tidak lagi hardcoded 30.

Cocok untuk junior/AI murah: ya.

### Stage 3 - Implementasi decision logic Pan-Tompkins

Tujuan: mengganti fixed threshold menjadi adaptive QRS detector yang sesuai teori.

Tugas:

- implementasikan peak candidate extraction pada sinyal terintegrasi;
- tambahkan state `SPKI`, `NPKI`, `THRESHOLD_I1`, `THRESHOLD_I2`;
- tambahkan threshold pasangan untuk filtered signal jika pendekatan dual-domain dipakai;
- implementasikan refractory period sekitar 200 ms;
- implementasikan RR interval tracking dan search-back;
- tambahkan logika penolakan T-wave berdasarkan slope/interval.

Output selesai:

- ada fungsi `detect_qrs_pan_tompkins(...)` yang menerima sinyal kontinu dan mengembalikan index QRS;
- fungsi tersebut punya test skenario beat hilang, noise peak, dan T-wave;
- tidak ada lagi threshold tunggal `0.4 * max(signal)` sebagai logika utama.

Cocok untuk junior/AI murah: pecah menjadi beberapa task kecil.

### Stage 4 - Peak alignment dan BPM yang benar

Tujuan: memastikan peak yang dilaporkan adalah lokasi R sebenarnya pada raw/filtered ECG.

Tugas:

- hitung total processing delay dari pipeline;
- sesudah kandidat QRS ditemukan di integrated signal, lakukan pencarian lokal pada band-passed/raw signal untuk mengunci posisi R sesungguhnya;
- hitung RR interval hanya pada data kontinu yang valid;
- nonaktifkan atau beri warning BPM jika user masih membuka beat-segment dataset.

Output selesai:

- peak marker pada GUI berada di sekitar puncak R asli, bukan sekadar puncak integrated signal;
- BPM hanya muncul bila sumber data memang mendukung RR interval nyata.

Cocok untuk junior/AI murah: ya.

### Stage 5 - Validasi terhadap anotasi referensi

Tujuan: mengubah project dari demo menjadi implementasi yang bisa diuji.

Tugas:

- buat evaluator dengan tolerance matching, misalnya +/- 150 ms atau tolerance yang disepakati;
- hitung `TP`, `FP`, `FN`, sensitivity, positive predictivity, dan detection error rate;
- siapkan minimal 3 rekaman uji: relatif bersih, noisy, dan arrhythmia;
- tambahkan regression test berbasis fixture kecil.

Output selesai:

- ada script evaluasi yang menghasilkan metrik;
- ada baseline metric sebelum dan sesudah perbaikan;
- ada test yang gagal bila detektor regress.

Cocok untuk junior/AI murah: ya.

### Stage 6 - Rapikan GUI agar merefleksikan pipeline yang benar

Tujuan: memastikan UI tidak menyesatkan terhadap stage algoritma.

Tugas:

- pisahkan tampilan `low_pass` dan `band_pass` karena saat ini menu "Low-pass" masih menuju `band_pass`;
- tampilkan peak candidate, accepted QRS, dan threshold bila perlu untuk debugging;
- tampilkan mode data aktif: beat snippet vs continuous record;
- tampilkan status valid/invalid untuk BPM.

Output selesai:

- GUI sesuai dengan stage algoritma yang sebenarnya;
- user tidak salah mengira bahwa semua peak yang tampil sudah setara dengan QRS Pan-Tompkins final.

Cocok untuk junior/AI murah: ya.

## Urutan Implementasi yang Disarankan

Urutan aman untuk executor junior:

1. Stage 1 - fondasi data
2. Stage 2 - koreksi preprocessing
3. Stage 4 - delay alignment dasar
4. Stage 3 - adaptive decision logic
5. Stage 5 - evaluasi metrik
6. Stage 6 - perapian GUI

Alasan urutan ini:

- decision logic tidak akan valid bila data input masih salah;
- evaluasi metrik tidak bermakna bila peak alignment belum benar;
- GUI sebaiknya dirapikan setelah perilaku algoritma stabil.

## Paket Tugas yang Bisa Didelegasikan ke Junior Programmer / AI Murah

### Paket A - Data loader kontinu

- mulai dari dukungan untuk `data/16265.{hea,dat,atr}`;
- buat `continuous_loader.py`;
- definisikan API `load_signal()` dan `load_annotations()`;
- tambah fixture data kecil untuk test.

### Paket B - Koreksi filter

- perbaiki low-pass dan high-pass;
- tambahkan unit test impulse/step response;
- tambahkan helper hitung total delay stage.

### Paket C - Refactor detector

- pindahkan `_detect_r_peaks()` menjadi modul detector terpisah;
- implementasikan adaptive threshold state machine;
- tambahkan test untuk refractory period dan search-back.

### Paket D - Evaluasi

- buat script evaluasi terhadap anotasi;
- ekspor metrik ke console atau CSV;
- buat baseline hasil.

### Paket E - GUI

- perbaiki mapping menu view;
- tampilkan mode data dan status validitas BPM;
- sinkronkan marker peak dengan hasil alignment final.

## Definition of Done

Project baru bisa disebut lebih sesuai teori Willis J. Tompkins bila:

- input berasal dari ECG kontinu, bukan konkatenasi beat snippet;
- pipeline filter sesuai formula referensi;
- moving window mengikuti basis durasi fisik, bukan angka hardcoded yang tidak dijustifikasi;
- QRS detection memakai adaptive threshold + RR logic + search-back;
- peak yang dilaporkan sudah dikoreksi terhadap delay pipeline;
- performa dievaluasi terhadap anotasi referensi.
