# WONB-Cascade v2

Cascade yang mendiagnosis dari gejala klinis dulu dan hanya meminta hasil biopsi bila model ragu.

## Yang diperbaiki dari v1
| | v1 | v2 |
|---|---|---|
| Tahap 1 (klinis) | WONB saja | rata-rata probabilitas **WONB + regresi logistik** |
| Aturan ambang | "akurasi pasien yang dilewati ≥ target" (meleset dari target) | **ε: akurasi maksimal yang rela hilang dibanding biopsi untuk semua** |
| Pengaman | tidak ada | mode **konservatif** (batas atas bootstrap) |
| Pemakaian | skrip evaluasi | kelas `CascadeV2` dengan `triage`, `diagnose`, `set_policy` |

Tahap 2 tetap WONB pada semua fitur. Ensemble di tahap 2 tidak konsisten antar seed, jadi tidak dipakai.

## Cara pengujian
- Pemilihan desain: seed 100. Konfirmasi: seed 200. Hasil akhir: **seed 300 yang belum pernah dipakai**,
  5-fold × 4 ulangan, **sepenuhnya bersarang** (ambang ditentukan hanya dari data latih tiap lipatan).
- Skrip `derm_model_v2.py` mereproduksi tabel di bawah.

## Hasil (seed 300, rata-rata 4 ulangan)
| Kebijakan | Biopsi | Akurasi | Kehilangan vs biopsi semua |
|---|---|---|---|
| Biopsi untuk semua | 100% | 98,6% | 0 |
| ε = 1 poin | 33,0% | 97,7% | 0,96 poin |
| ε = 1 poin, konservatif | 37,8% | 98,0% | 0,61 poin |
| ε = 2 poin | 26,3% | 96,8% | 1,84 poin |
| ε = 2 poin, konservatif | 29,9% | 97,3% | 1,37 poin |

Kurva lengkap: `tradeoff_v1_vs_v2.png`.

## Seberapa besar perbaikannya
- Pada akurasi sama (≈97,7%), tahap 1 gabungan memerlukan **sekitar 7 poin biopsi lebih sedikit** daripada
  WONB saja (33% vs 40%); arahnya sama di 3 dari 4 ulangan. Pada ε longgar (≥3 poin) selisihnya hilang.
- Dibanding aturan v1, pada tingkat biopsi yang sama (≈31%) akurasi naik dari 96,9% ke sekitar 97,3–97,7%.
- Tahap 1 gabungan juga sedikit lebih baik sebagai pemilah (AURC turun ±10%), tetapi interval bootstrap
  di dua seed menyentuh nol. **Anggap ini perbaikan kecil yang konsisten, bukan terbukti pasti.**

## Batas yang harus diingat
- Aturan ε "titik" tepat sasaran **rata-rata** (0,96 vs target 1,0), tetapi per-ulangan kehilangannya
  0,55–1,37 poin, jadi bisa melewati ε. Pakai mode konservatif bila itu penting.
- Akurasi dengan biopsi untuk semua tetap ≈98%, dan tidak lebih baik dari Extra Trees/Random Forest.
  Perbaikan ini ada pada **penghematan biopsi**, bukan akurasi mentah.
- 366 pasien, satu dataset, tidak ada validasi eksternal. Semua pasien memang sudah dibiopsi, jadi
  "biopsi dilewati" adalah simulasi retrospektif. Bukan alat klinis.

## Pakai
```python
from derm_model_v2 import CascadeV2, load
X, y, clinical = load("dermatology_database_1.csv")
m = CascadeV2(clinical, eps=0.01).fit(X, y)
labels, conf, needs_biopsy = m.triage(X[clinical])   # hanya gejala klinis
final, needs_biopsy = m.diagnose(X)                  # biopsi dipakai hanya untuk yang ditandai
m.set_policy(eps=0.02, conservative=True)            # ubah trade-off tanpa melatih ulang
```
Butuh `derm_model.py` (v1) di folder yang sama untuk kelas WONB.
