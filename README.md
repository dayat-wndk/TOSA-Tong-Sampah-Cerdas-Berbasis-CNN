# TOSA — Tong Sampah Cerdas Berbasis CNN untuk Klasifikasi Sampah Organik dan Anorganik

Proyek **TOSA** merupakan sistem klasifikasi gambar berbasis **Convolutional Neural Network (CNN)** menggunakan TensorFlow/Keras untuk membedakan sampah **Organik** dan **Anorganik** secara otomatis.

## Fitur & Alur Pipeline

Notebook [TOSA_Tong_Sampah_Cerdas_Berbasis_CNN_untuk_Klasifikasi_Sampah_Organik_dan_Anorganik.ipynb](./TOSA_Tong_Sampah_Cerdas_Berbasis_CNN_untuk_Klasifikasi_Sampah_Organik_dan_Anorganik.ipynb) mencakup tahapan lengkap berikut:

1. **Persiapan & Validasi Data**
   - Mengunduh dataset secara otomatis via `kagglehub`
   - Pemeriksaan struktur folder kelas (`Organik` & `Anorganik`) serta perhitungan jumlah gambar di tiap sub-kategori
   - Validasi integritas file gambar menggunakan `PIL.Image.verify()` (10.359 gambar valid, 0 gambar rusak)
   - Visualisasi sampel acak dari beberapa sub-kategori

2. **Preprocessing & Pembagian Data**
   - Mengubah ukuran gambar menjadi `128 × 128` piksel (RGB)
   - Pelabelan biner: `Organik = 0`, `Anorganik = 1`
   - Normalisasi nilai piksel ke rentang `0.0 – 1.0` (`X / 255.0`)
   - Pembagian dataset secara *stratified* (`random_state=42`):
     - **Training:** 7.251 gambar (70%)
     - **Validation:** 1.554 gambar (15%)
     - **Testing:** 1.554 gambar (15%)

3. **Arsitektur & Pelatihan Model CNN**
   - Model `Sequential` dengan 3 blok konvolusi (`Conv2D` 32, 64, 128 filter + `MaxPooling2D`), `Flatten`, `Dense(128, relu)`, `Dropout(0.5)`, dan output `Dense(1, sigmoid)`
   - Total parameter: **3.304.769** (~12,61 MB)
   - Optimizer: `adam` | Loss: `binary_crossentropy` | Epochs: `20` | Batch size: `32`

4. **Evaluasi & Uji Prediksi**
   - Grafik akurasi & loss (*Training* vs *Validation*)
   - *Confusion Matrix* dan *Classification Report* pada 1.554 data uji
   - Uji coba prediksi gambar baru dengan fitur upload Google Colab (`google.colab.files.upload()`)

## Ringkasan Hasil Evaluasi

Berdasarkan hasil *Classification Report* pada **1.554 data testing**:

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Organik** | 0.86 | 0.78 | 0.82 | 697 |
| **Anorganik** | 0.83 | 0.89 | 0.86 | 857 |
| **Akurasi Keseluruhan** | — | — | **0.84 (84%)** | **1.554** |

## Dataset

Detail lengkap mengenai sumber, link Kaggle, serta distribusi 17 sub-kategori dataset dapat dilihat pada berkas **[DATASET.md](./DATASET.md)**.

## Prasyarat & Cara Menjalankan

Proyek ini dirancang untuk dijalankan di **Google Colab** (disarankan menggunakan runtime GPU T4):

```bash
pip install kagglehub tensorflow numpy pillow matplotlib scikit-learn
```

1. Buka file notebook `.ipynb` di Google Colab.
2. Aktifkan **GPU** pada menu `Runtime > Change runtime type`.
3. Jalankan seluruh *cell* secara berurutan dari atas hingga bawah.
4. Pada *cell* terakhir, unggah gambar sampah untuk melihat hasil prediksi kelas beserta tingkat keyakinannya.
