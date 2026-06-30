# Tugas Autoencoder - Citra Fashion-MNIST[cite: 1]

Proyek ini merupakan implementasi model Autoencoder untuk mereduksi dimensi (kompresi) dan merekonstruksi citra dari dataset Fashion-MNIST. Proses *training* dilakukan menggunakan Kaggle Notebook, sedangkan proses inferensi/rekonstruksi dilakukan secara lokal melalui terminal menggunakan file model (.pth) yang telah disimpan.

## Anggota Tim
* **Nama:** [Isi Nama Kak Ami]
* **NIM:** [Isi NIM Kak Ami]

---

## Spesifikasi Lingkungan (Environment)
* **Python Version:** Python 3.12+
* **Library Utama:**
  * `torch` (PyTorch)
  * `torchvision`
  * `pandas`
  * `numpy`
  * `matplotlib`
  * `tqdm`
  * `easydict`

---

## Cara Menjalankan Proyek

### 1. Training di Kaggle Notebook
1. Buka website **Kaggle** dan buat notebook baru.
2. Masukkan dataset **Fashion-MNIST** ke dalam input notebook.
3. Aktifkan *Accelerator* **GPU** pada bagian *Settings* kanan bawah.
4. *Copy-paste* kode yang ada di file `autoencoder-fashion-mnist.ipynb` ke dalam cell Kaggle.
5. Jalankan kode untuk masing-masing eksperimen ukuran *latent dimension* (**2, 8, dan 32**).
6. Unduh file model berformat `.pth` yang dihasilkan dari folder `/kaggle/working/` ke komputer lokal Anda.

### 2. Rekonstruksi dari Terminal Lokal
1. Pastikan semua file model (`autoencoder_dim2.pth`, dll) dan dataset (`fashion-mnist_test.csv`) berada dalam satu folder yang sama dengan skrip `reconstruction.py`.
2. Buka Terminal atau Command Prompt, lalu masuk ke direktori proyek tersebut.
3. Jalankan perintah terminal dengan menyertakan argumen yang sesuai.

---

## Contoh Perintah Terminal

Untuk menjalankan rekonstruksi gambar berdasarkan indeks data tertentu, gunakan perintah berikut:

**Eksperimen Latent Dimension 2 (Indeks Gambar 25):**
```bash

Eksperimen Latent Dimension 8 (Indeks Gambar 25):
python reconstruction.py --model autoencoder_dim8.pth --latent_dim 8 --index 25 --csv_test fashion-mnist_test.csv

Eksperimen Latent Dimension 32 (Indeks Gambar 25):
python reconstruction.py --model autoencoder_dim32.pth --latent_dim 32 --index 25 --csv_test fashion-mnist_test.csv
python reconstruction.py --model autoencoder_dim2.pth --latent_dim 2 --index 25 --csv_test fashion-mnist_test.csv

Daftar File Output yang Dihasilkan
Setelah menjalankan program terminal di atas, sistem akan otomatis menghasilkan file luaran berikut di dalam direktori aktif:

original.png: File gambar asli dari dataset Fashion-MNIST berdasarkan indeks terpilih.

reconstructed.png: File gambar hasil rekonstruksi ulang oleh bagian decoder model.

comparison.png: File visualisasi yang menggabungkan gambar asli dan gambar hasil rekonstruksi secara berdampingan untuk mempermudah analisis perbandingan.
