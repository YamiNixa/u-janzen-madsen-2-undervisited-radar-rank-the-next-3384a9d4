# Undervisited Radar — rebuild

Program Python (stdlib saja) yang membaca satu snapshot game Roblox dan
menulis daftar maksimal 10 game di bawah 25.000 visits yang paling mungkin
menembus 100.000 visits dalam 30 hari ke depan, paling yakin dulu.

## Cara kerja

Untuk tiap game yang eligible, program memproyeksikan 30 hari ke depan dari
14 hari terakhirnya:

- **level**: rata-rata 3 hari terakhir, tiap hari dibatasi 2,5x median 5 hari
  terakhir supaya satu hari viral tidak dikira audiens yang bertahan;
- **tren**: slope log-linear kunjungan harian sejak rilis, dibatasi;
- **daya tahan**: pangsa favorit dan durasi sesi rata-rata, masing-masing
  dibandingkan dengan nilai tipikal dan dibatasi, digabung jadi satu
  pengali;
- proyeksi berjalan 30 hari dari level itu, trennya mengecil sedikit tiap
  hari (tidak ada launch yang mempertahankan laju awalnya sebulan penuh).

Total proyeksi diubah jadi probabilitas lewat kurva logistik yang
berpusat di 100.000. Hanya game di atas ambang yang dicantumkan; kalau
tidak ada yang lolos, jawabannya daftar kosong — satu-satunya jawaban
yang mendapat skor di minggu ketika tidak ada game yang breakout. Satu
kandidat marjinal yang sendirian tanpa runner-up di belakangnya
diperlakukan sama.

## File

- `main.py` — programnya; membaca snapshot dari `/input/<id>.in` (atau
  argv) dan menulis `{"ranked": [...]}` ke `/output/<id>.out`.
- `weights.json` — semua konstanta model (ambang, batas, skala).
- `README.md` — file ini.

Deterministik dan hanya memakai standard library Python.
