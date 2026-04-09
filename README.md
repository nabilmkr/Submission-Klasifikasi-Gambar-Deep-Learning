# 🐛 Proyek Klasifikasi Gambar: Deteksi Hama Serangga (IP102)

> **Submission Proyek Akhir — Kelas Belajar Fundamental Deep Learning (Dicoding)**

| Informasi | Detail |
|---|---|
| **Nama** | Nabil Makarim |
| **Email** | nabilmkr16@gmail.com |
| **ID Dicoding** | B25B10I013 |

---

## 📋 Deskripsi Proyek

Proyek ini merupakan submission akhir dari kelas **Belajar Fundamental Deep Learning** di Dicoding. Tujuan utamanya adalah membangun model *Deep Learning* untuk **mengklasifikasikan gambar hama serangga** menggunakan subset dari dataset **IP102** (Insect Pest Dataset).

Model dibangun dengan pendekatan **Transfer Learning** menggunakan arsitektur **DenseNet121** yang telah di-*pretrain* pada dataset ImageNet, kemudian dilakukan **Fine-Tuning** pada 50 *layer* terakhir agar model mampu mengenali karakteristik visual spesifik dari hama serangga.

### 🎯 Hasil Performa Model

| Metrik | Training | Validasi |
|---|---|---|
| **Akurasi Terbaik** | ~98.86% | ~88.76% |
| **Loss Terendah** | ~0.18 | ~0.62 |

> Model dihentikan otomatis oleh *Early Stopping* callback pada **Epoch 46** (dengan bobot terbaik dari **Epoch 36**).

---

## 📂 Struktur Proyek

```
📦 Submission Belajar Fundamental Deep Learning ( Klasifikasi Gambar )
├── 📓 Submission_Project_Akhir_Kelas_Fundamental_Deep_Learning.ipynb  # Notebook utama
├── 🖼️ test_inference.jpg                                               # Gambar sampel untuk inferensi
├── 📄 requirements.txt                                                 # Daftar dependensi
├── 📁 saved_model/                                                     # Model dalam format SavedModel
│   ├── saved_model.pb
│   ├── fingerprint.pb
│   ├── assets/
│   └── variables/
├── 📁 tfjs_model/                                                      # Model dalam format TensorFlow.js
│   ├── model.json
│   └── group1-shard[1-8]of8.bin
└── 📁 tflite/                                                          # Model dalam format TensorFlow Lite
    ├── model.tflite
    └── label.txt
```

---

## 📊 Dataset

**Sumber:** [IP02 Dataset (Kaggle)](https://www.kaggle.com/datasets/rtlmhjbn/ip02-dataset)

Dataset IP102 merupakan dataset klasifikasi hama serangga berskala besar. Pada proyek ini, dipilih **5 kelas teratas** berdasarkan jumlah citra terbanyak untuk memenuhi kriteria minimal dataset (≥ 10.000 citra).

| Kelas | Jumlah Citra |
|---|---|
| Kelas 101 | 3.444 |
| Kelas 67 | 3.186 |
| Kelas 70 | 3.048 |
| Kelas 24 | 2.456 |
| Kelas 51 | 1.138 |
| **Total** | **13.272** |

### Pembagian Data

- **Data Training:** 10.620 citra (80%)
- **Data Validasi:** 2.652 citra (20%)

---

## 🏗️ Arsitektur Model

Model dibangun secara **Sequential** dengan lapisan-lapisan berikut:

```
┌─────────────────────────────┬──────────────────────┬─────────────┐
│ Layer (type)                │ Output Shape         │ Param #     │
├─────────────────────────────┼──────────────────────┼─────────────┤
│ DenseNet121 (Functional)    │ (None, 7, 7, 1024)   │ 7.037.504   │
│ Conv2D (128 filter, 3x3)   │ (None, 7, 7, 128)    │ 1.179.776   │
│ MaxPooling2D (2x2)         │ (None, 3, 3, 128)    │ 0           │
│ GlobalAveragePooling2D     │ (None, 128)          │ 0           │
│ Dense (256, ReLU + L2)     │ (None, 256)          │ 33.024      │
│ Dropout (0.6)              │ (None, 256)          │ 0           │
│ Dense (5, Softmax)         │ (None, 5)            │ 1.285       │
└─────────────────────────────┴──────────────────────┴─────────────┘
 Total params: 8.251.589 (31,48 MB)
 Trainable params: 2.289.733 (8,73 MB)
 Non-trainable params: 5.961.856 (22,74 MB)
```

### Detail Arsitektur

1. **DenseNet121 (Pre-trained pada ImageNet)**
   - Digunakan sebagai *feature extractor* (Transfer Learning)
   - 50 *layer* terakhir di-*unfreeze* untuk Fine-Tuning
   - `include_top=False` agar *fully-connected layer* bawaan tidak ikut dimuat

2. **Conv2D (128 filter, 3×3, ReLU)**
   - Layer konvolusi tambahan untuk memenuhi syarat kelulusan kelas

3. **MaxPooling2D (2×2)**
   - Mereduksi dimensi spasial dari *feature map*

4. **GlobalAveragePooling2D**
   - Mereduksi dimensi fitur agar lebih efisien secara komputasi

5. **Dense (256, ReLU) + Regularisasi L2 (0.01)**
   - *Fully Connected Layer* dengan mekanisme penalti L2 untuk mencegah *overfitting*

6. **Dropout (0.6)**
   - Memutus 60% neuron secara acak selama pelatihan untuk meningkatkan ketahanan model

7. **Dense (5, Softmax)**
   - Layer output yang menghasilkan distribusi probabilitas untuk 5 kelas hama

---

## 🔧 Teknik yang Digunakan

### Data Augmentation

Diterapkan untuk memitigasi *overfitting* dengan transformasi berikut:

| Parameter | Nilai | Deskripsi |
|---|---|---|
| `rescale` | 1./255 | Normalisasi piksel ke rentang [0, 1] |
| `rotation_range` | 30° | Rotasi spasial acak |
| `width_shift_range` | 0.2 | Translasi horizontal |
| `height_shift_range` | 0.2 | Translasi vertikal |
| `shear_range` | 0.2 | Transformasi geser |
| `zoom_range` | 0.2 | Variasi skala |
| `horizontal_flip` | True | Pencerminan horizontal |
| `fill_mode` | 'nearest' | Interpolasi piksel kosong |

### Hyperparameter & Callbacks

| Parameter | Nilai |
|---|---|
| **Optimizer** | Adam (learning rate: 1e-4) |
| **Loss Function** | Categorical Crossentropy |
| **Batch Size** | 128 |
| **Ukuran Input Gambar** | 224 × 224 px |
| **Jumlah Epoch Maksimum** | 70 |

**3 Callback yang Digunakan:**

1. **TargetAccuracyCallback** — Menghentikan pelatihan jika akurasi training & validasi ≥ 92%
2. **EarlyStopping** — Menghentikan pelatihan jika `val_loss` tidak membaik selama 10 epoch, lalu mengembalikan bobot terbaik
3. **ReduceLROnPlateau** — Mengurangi *learning rate* sebesar 50% jika `val_loss` tidak membaik selama 3 epoch (min LR: 1e-6)

---

## 📦 Format Model yang Dihasilkan

Model diekspor dalam **3 format** untuk mendukung berbagai *deployment*:

| Format | Lokasi | Kegunaan |
|---|---|---|
| **SavedModel** | `saved_model/` | Deployment di server (TF Serving) |
| **TensorFlow Lite** | `tflite/` | Deployment di perangkat mobile (Android/iOS) |
| **TensorFlow.js** | `tfjs_model/` | Deployment di web browser |

---

## 🚀 Cara Menjalankan

### Prasyarat

Pastikan dependensi telah terinstall. Anda bisa menginstalnya melalui:

```bash
pip install -r requirements.txt
```

### Dependensi Utama

| Library | Versi |
|---|---|
| TensorFlow | 2.19.0 |
| TensorFlow.js (Python) | 4.22.0 |
| Matplotlib | 3.10.8 |
| NumPy | ≥ 1.24.0 |
| OpenCV (contrib + headless) | 4.13.0.92 |
| Scikit-learn | ≥ 1.3.0 |
| Seaborn | 0.13.2 |
| Split-folders | ≥ 0.5.1 |

### Menjalankan Notebook

1. Buka `Submission_Project_Akhir_Kelas_Fundamental_Deep_Learning.ipynb` di **Google Colab** (disarankan menggunakan GPU T4).
2. Dataset IP102 sudah disiapkan dan diproses langsung melalui Google Drive atau Kaggle API.
3. Jalankan seluruh sel secara berurutan.

### Alur Eksekusi Notebook

```
1. Import Library
       ↓
2. Data Loading (Unduh dataset IP102 dari Kaggle)
       ↓
3. Filtering & Preprocessing Dataset (Pilih 5 kelas, OpenCV preprocessing)
       ↓
4. Data Augmentation & Split (80% Latih, 20% Validasi via split-folders)
       ↓
5. Membangun Model (DenseNet121 + Custom Layers)
       ↓
6. Training (dengan 3 Callback)
       ↓
7. Evaluasi & Visualisasi (Akurasi, Loss, Confusion Matrix, Classification Report)
       ↓
8. Konversi Model (SavedModel, TFLite, TF.js)
```

---

## 📈 Visualisasi Training

Model menunjukkan konvergensi yang baik selama proses pelatihan:
- **Akurasi training** terus meningkat secara konsisten hingga mencapai ~98%
- **Akurasi validasi** stabil di kisaran ~87–89%
- **Loss training** terus menurun
- **Loss validasi** cenderung menurun meskipun terdapat fluktuasi kecil

*Learning rate* secara otomatis direduksi oleh `ReduceLROnPlateau` pada epoch 27, 31, 34, 39, 42, dan 45 untuk optimasi konvergensi.

---

## 📜 Lisensi

Proyek ini dibuat sebagai bagian dari submission pada platform [Dicoding](https://www.dicoding.com/).
Dataset IP102 menggunakan lisensi *Copyright Authors*.

---

## 🙏 Ucapan Terima Kasih

Terima kasih kepada **Dicoding Indonesia** dan **Bootcamp Dicoding** atas kesempatan belajar yang luar biasa di kelas Belajar Fundamental Deep Learning.
