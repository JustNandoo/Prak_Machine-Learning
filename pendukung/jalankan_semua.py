from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from zoneinfo import ZoneInfo
import io
import json
import math
import runpy
import sys
import tokenize


ROOT = Path(__file__).resolve().parent.parent
MODUL = {
    "M1": ROOT / "pendukung/python/Find_S.py",
    "M2": ROOT / "pendukung/python/Naive_Bayes.py",
    "M3": ROOT / "pendukung/python/Probabilitas_Bersyarat.py",
    "M4": ROOT / "pendukung/python/Naive_Bayes_Bermain_Olah_Raga.py",
}
NOTEBOOK = {
    "M1": ROOT / "M1_Find_S/Find_S.ipynb",
    "M2": ROOT / "M2_Naive_Bayes/Naive_Bayes.ipynb",
    "M3": ROOT / "M3_Probabilitas_Bersyarat/Probabilitas_Bersyarat.ipynb",
    "M4": ROOT / "M4_Naive_Bayes_Bermain_Olah_Raga/Naive_Bayes_Bermain_Olah_Raga.ipynb",
}


def verifikasi(namespace):
    hasil = []

    def cek(nama, aktual, harapan):
        if isinstance(aktual, float) or isinstance(harapan, float):
            sesuai = math.isclose(float(aktual), float(harapan), abs_tol=1e-12)
        else:
            sesuai = aktual == harapan
        hasil.append({
            "pemeriksaan": nama,
            "aktual": str(aktual),
            "harapan_laprak": str(harapan),
            "lulus": bool(sesuai),
        })

    m1 = namespace["M1"]
    cek("M1 jumlah data", len(m1["dtTraining"]), 6)
    cek("M1 hipotesis Ya", m1["hipotesa"]["Ya"], ["Cerah", "Normal", "*"])
    cek("M1 hipotesis Tidak", m1["hipotesa"]["Tidak"], ["Hujan", "Tinggi", "*"])
    cek("M1 pertanyaan cuaca cerah", m1["prediksi"](["Cerah", "*", "*"]), "Ya")
    cek("M1 pertanyaan cerah normal", m1["prediksi"](["Cerah", "Normal", "*"]), "Ya")
    cek("M1 cuaca hujan", m1["prediksi"](["Hujan", "Tinggi", "*"]), "Tidak")
    cek("M1 input ambigu", m1["prediksi"](["*", "*", "*"]), "Ambigu")
    cek("M1 input tidak dikenal", m1["prediksi"](["Mendung", "Normal", "*"]), "Tidak diketahui")

    m2 = namespace["M2"]
    for nama, harapan in {
        "p_y": Fraction(8, 25),
        "p_x_given_y": Fraction(9, 16),
        "p_not_x_given_y": Fraction(7, 16),
        "p_bekerja_laki": Fraction(23, 45),
        "p_bekerja_wanita": Fraction(7, 45),
        "p_bekerja": Fraction(2, 3),
        "hasil_hmap": "Sakit paru-paru",
        "hasil_ikan": "Gurami",
        "hasil_laptop": "iya",
    }.items():
        cek(f"M2 {nama}", m2[nama], harapan)
    cek("M2 skor Lele", m2["skor_ikan"]["Ikan Lele"], Fraction(0))
    cek("M2 skor Gurami", m2["skor_ikan"]["Gurami"], Fraction(1, 25))
    cek("M2 posterior Gurami", m2["posterior_ikan"]["Gurami"], Fraction(1))
    cek("M2 skor laptop iya", m2["skor_laptop"]["iya"], Fraction(16, 567))
    cek("M2 skor laptop tidak", m2["skor_laptop"]["tidak"], Fraction(6, 875))
    cek("M2 posterior laptop iya", m2["posterior_laptop"]["iya"], Fraction(1000, 1243))
    cek("M2 posterior laptop tidak", m2["posterior_laptop"]["tidak"], Fraction(243, 1243))

    m3 = namespace["M3"]
    harapan_m3 = {
        "df_hasil_1": [Fraction(n, d) for n, d in [(20, 40), (20, 40), (50, 60), (10, 60), (20, 70), (50, 70), (20, 30), (10, 30)]],
        "df_hasil_2": [Fraction(n, d) for n, d in [(6, 8), (2, 8), (5, 12), (7, 12), (6, 11), (5, 11), (2, 9), (7, 9)]],
        "df_hasil_3_status": [Fraction(n, 7) for n in [1, 0, 1, 1, 1, 3]] + [Fraction(n, 13) for n in [1, 5, 2, 4, 1, 0]],
        "df_hasil_3_profil": [Fraction(n, d) for n, d in [(1, 2), (1, 2), (0, 5), (5, 5), (1, 3), (2, 3), (1, 5), (4, 5), (1, 2), (1, 2), (3, 3), (0, 3)]],
    }
    for nama, harapan in harapan_m3.items():
        tabel = m3[nama]
        cek(f"M3 jumlah baris {nama}", len(tabel), len(harapan))
        for (_, baris), nilai in zip(tabel.iterrows(), harapan):
            cek(f"M3 {nama} {baris['Notasi']}", Fraction(baris["Pecahan"]), nilai)
    cek("M3 total probabilitas", m3["jumlah_peluang"], 40)
    cek("M3 total responden", m3["total_responden"], 20)
    cek("M3 total hipertensi ya", m3["total_ya"], 7)

    m4 = namespace["M4"]
    cek("M4 jumlah data awal", len(m4["df"]), 14)
    cek("M4 D7 tetap No", m4["df"].loc[6, "PlayTennis"], "No")
    cek("M4 jumlah Yes awal", int((m4["df"]["PlayTennis"] == "Yes").sum()), 8)
    for tahap, kunci, yes, no, posterior, prediksi in [
        ("awal", "awal", Fraction(3, 448), Fraction(2, 63), Fraction(27, 155), "No"),
        ("D15", "learner_1", Fraction(4, 243), Fraction(4, 135), Fraction(5, 14), "No"),
        ("D16", "learner_2", Fraction(3, 100), Fraction(1, 36), Fraction(27, 52), "Yes"),
    ]:
        skor = m4[f"skor_{kunci}"]
        cek(f"M4 {tahap} skor Yes", skor["Yes"], yes)
        cek(f"M4 {tahap} skor No", skor["No"], no)
        cek(f"M4 {tahap} posterior Yes", skor["Yes"] / sum(skor.values()), posterior)
        cek(f"M4 {tahap} prediksi", m4[f"hasil_{kunci}"], prediksi)

    for nama, path in MODUL.items():
        with tokenize.open(path) as file:
            komentar = [t for t in tokenize.generate_tokens(file.readline) if t.type == tokenize.COMMENT]
        cek(f"{nama} jumlah komentar Python", len(komentar), 0)
        notebook = json.loads(NOTEBOOK[nama].read_text())
        jumlah_komentar = 0
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                sumber = "".join(cell["source"])
                jumlah_komentar += sum(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(sumber).readline))
        cek(f"{nama} jumlah komentar notebook", jumlah_komentar, 0)
    return hasil


def main():
    output = ROOT / "hasil_run"
    output.mkdir(exist_ok=True)
    namespace = {}
    for nama, path in MODUL.items():
        terminal = io.StringIO()
        with redirect_stdout(terminal), redirect_stderr(terminal):
            namespace[nama] = runpy.run_path(str(path), run_name="__main__")
        (output / f"{path.stem}.txt").write_text(terminal.getvalue())
        print(f"{nama}: berhasil dijalankan -> hasil_run/{path.stem}.txt")
    pemeriksaan = verifikasi(namespace)
    gagal = [item for item in pemeriksaan if not item["lulus"]]
    laporan = {
        "waktu": datetime.now(ZoneInfo("Asia/Jakarta")).isoformat(),
        "interpreter": sys.executable,
        "python": sys.version,
        "jumlah_pemeriksaan": len(pemeriksaan),
        "lulus": len(pemeriksaan) - len(gagal),
        "gagal": len(gagal),
        "rincian": pemeriksaan,
    }
    (output / "verifikasi.json").write_text(json.dumps(laporan, ensure_ascii=False, indent=2) + "\n")
    print(f"Verifikasi laprak: {laporan['lulus']}/{laporan['jumlah_pemeriksaan']} pemeriksaan lulus.")
    if gagal:
        for item in gagal:
            print(item)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
