# Cascade Biopsi-sesuai-Kebutuhan berbasis Weighted Ordinal Naive Bayes (WONB)

## Data
366 pasien, 6 penyakit kulit eritemato-skuamosa (20–112 pasien per kelas). 12 ciri klinis (11 temuan
pemeriksaan + umur) dan 22 ciri histopatologis (butuh biopsi), diberi nilai 0–3. 8 umur kosong.

## Model
**WONB**: Naive Bayes untuk ciri bertingkat dengan (1) pelicinan ordinal (nilai bertetangga saling meminjam
bobot), (2) satu bobot per ciri yang dipelajari dan ditarik ke 1, (3) cross-fitting saat belajar bobot.

**Cascade**
1. **Tahap 1** memakai hanya ciri klinis. Probabilitasnya = rata-rata WONB dan regresi logistik.
   Bila keyakinan ≥ ambang, diagnosis langsung diberikan.
2. **Tahap 2** (WONB, semua ciri) dipakai hanya untuk pasien yang ditandai perlu biopsi.
3. **Ambang** ditentukan dari satu angka, **ε**: akurasi maksimal yang rela hilang dibanding biopsi untuk
   semua pasien. Diperkirakan dari prediksi out-of-fold pada data latih. Mode `conservative` memakai batas
   atas bootstrap sebagai pengaman. `set_policy()` mengubah ε tanpa melatih ulang.

## Hasil
Nested repeated CV (5-fold × 4 ulangan, ambang hanya dari data latih tiap lipatan):

| Kebijakan | Pasien dibiopsi | Akurasi | Kehilangan vs biopsi semua | Terburuk per ulangan |
|---|---|---|---|---|
| Biopsi untuk semua | 100% | 98,6% | 0 | 0 |
| ε = 1 poin | 33,0% | 97,7% | 0,96 poin | 1,37 poin |
| ε = 1 poin, konservatif | 37,8% | 98,0% | 0,61 poin | 1,09 poin |
| ε = 2 poin | 26,3% | 96,8% | 1,84 poin | 2,46 poin |
| ε = 2 poin, konservatif | 29,9% | 97,3% | 1,37 poin | 1,91 poin |

Grafik: `tradeoff.png`. Tabel lengkap: `validation_summary.csv`.

Artinya: sekitar dua pertiga pasien dapat didiagnosis tanpa biopsi dengan kehilangan akurasi sekitar 1 poin.

## Batas
- Ambang dari ε tepat sasaran **rata-rata**, tetapi pada ulangan tertentu kehilangannya bisa melebihi ε
  (kolom "terburuk"). Gunakan mode konservatif bila itu penting.
- Akurasi dengan biopsi untuk semua (≈98%) setara dengan model standar kuat seperti Random Forest/Extra Trees,
  bukan lebih baik. Kontribusi model ini adalah penghematan biopsi.
- Hanya 366 pasien dari satu dataset, tanpa validasi eksternal. Semua pasien aslinya sudah dibiopsi, jadi
  "biopsi dilewati" adalah simulasi retrospektif. Bukan alat diagnosis klinis.

## Pakai
```python
from derm_cascade import BiopsyCascade, load
X, y, clinical = load("dermatology_database_1.csv")
m = BiopsyCascade(clinical, eps=0.01).fit(X, y)
labels, confidence, needs_biopsy = m.triage(X[clinical])   # hanya ciri klinis
final, needs_biopsy = m.diagnose(X)                        # biopsi dipakai hanya untuk yang ditandai
m.set_policy(eps=0.02, conservative=True)                  # ubah trade-off tanpa melatih ulang
```
Validasi ulang: `python derm_cascade.py dermatology_database_1.csv` (dapat dilanjutkan bila terpotong).
Butuh numpy, pandas, scipy, scikit-learn, matplotlib.
