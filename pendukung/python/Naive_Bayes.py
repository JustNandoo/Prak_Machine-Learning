from IPython.display import display


from fractions import Fraction
from math import prod

import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

p_x = Fraction(3, 10)
p_y_given_x = Fraction(6, 10)
p_y_given_not_x = Fraction(2, 10)
p_y = p_y_given_x * p_x + p_y_given_not_x * (1 - p_x)
p_x_given_y = p_y_given_x * p_x / p_y
p_not_x_given_y = 1 - p_x_given_y
hasil_hmap = "Sakit paru-paru" if p_x_given_y > p_not_x_given_y else "Tidak sakit paru-paru"

print(f"P(Y) = {p_y} = {float(p_y):.4f}")
print(f"P(X|Y) = {p_x_given_y} = {float(p_x_given_y):.4f} ({float(p_x_given_y):.2%})")
print(f"P(~X|Y) = {p_not_x_given_y} = {float(p_not_x_given_y):.4f} ({float(p_not_x_given_y):.2%})")
print("Keputusan HMAP:", hasil_hmap)


ketenagakerjaan = pd.DataFrame(
    [[460, 40], [140, 260]],
    index=["Laki-laki", "Wanita"],
    columns=["Bekerja", "Menganggur"],
)
total_populasi = int(ketenagakerjaan.to_numpy().sum())
p_bekerja_laki = Fraction(int(ketenagakerjaan.loc["Laki-laki", "Bekerja"]), total_populasi)
p_bekerja_wanita = Fraction(int(ketenagakerjaan.loc["Wanita", "Bekerja"]), total_populasi)
p_bekerja = p_bekerja_laki + p_bekerja_wanita
display(ketenagakerjaan)
print("Jumlah populasi:", total_populasi)
print(f"P(Bekerja, Laki-laki) = {p_bekerja_laki} = {float(p_bekerja_laki):.4f} ({float(p_bekerja_laki):.2%})")
print(f"P(Bekerja, Wanita) = {p_bekerja_wanita} = {float(p_bekerja_wanita):.4f} ({float(p_bekerja_wanita):.2%})")
print(f"P(Bekerja) = {p_bekerja} = {float(p_bekerja):.4f}")


def klasifikasi_bayes(data, fitur, target, data_uji):
    skor = {}
    rincian = []
    for kelas in data[target].unique():
        kelompok = data[data[target] == kelas]
        jumlah = len(kelompok)
        prior = Fraction(jumlah, len(data))
        likelihood = []
        print(f"P({kelas}) = {prior} = {float(prior):.6f}")
        for atribut in fitur:
            cocok = int((kelompok[atribut] == data_uji[atribut]).sum())
            peluang = Fraction(cocok, jumlah)
            likelihood.append(peluang)
            rincian.append({
                "Kelas": kelas,
                "Atribut": atribut,
                "Nilai uji": data_uji[atribut],
                "Perhitungan": f"{cocok}/{jumlah}",
                "Likelihood": float(peluang),
            })
        skor[kelas] = prior * prod(likelihood)
        print(f"Likelihood gabungan = {prod(likelihood)} = {float(prod(likelihood)):.6f}")
        print(f"Skor({kelas}) = {skor[kelas]} = {float(skor[kelas]):.6f}")
    evidence = sum(skor.values())
    if evidence == 0:
        raise ValueError("Semua skor nol; posterior tidak dapat dinormalisasi.")
    posterior = {kelas: nilai / evidence for kelas, nilai in skor.items()}
    hasil = max(skor, key=skor.get)
    display(pd.DataFrame(rincian))
    for kelas, nilai in posterior.items():
        print(f"P({kelas}|X) = {nilai} = {float(nilai):.4f} ({float(nilai):.2%})")
    print("Prediksi:", hasil)
    return skor, posterior, hasil


data_ikan = pd.DataFrame([
    ["Panjang", "kecil", "ringan", "Ikan Lele"],
    ["Panjang", "sedang", "Berat", "Ikan Lele"],
    ["Panjang", "Lebar", "Berat", "Gurami"],
    ["Sedang", "kecil", "Berat", "Ikan Lele"],
    ["Sedang", "sedang", "ringan", "Ikan Lele"],
    ["Sedang", "Lebar", "Berat", "Gurami"],
    ["Kecil", "kecil", "ringan", "Gurami"],
    ["Kecil", "sedang", "ringan", "Gurami"],
    ["Kecil", "Lebar", "Berat", "Gurami"],
], columns=["Panjang", "Lebar", "Berat", "Jenis Ikan"])
uji_ikan = {"Panjang": "Panjang", "Lebar": "Lebar", "Berat": "Berat"}
display(data_ikan)
skor_ikan, posterior_ikan, hasil_ikan = klasifikasi_bayes(
    data_ikan, list(uji_ikan), "Jenis Ikan", uji_ikan
)


data_laptop = pd.DataFrame([
    ["<=30", "tinggi", "single", "punya", "tidak"],
    ["<=30", "tinggi", "single", "tidak", "tidak"],
    ["30...40", "tinggi", "single", "punya", "iya"],
    [">40", "sedang", "single", "punya", "iya"],
    [">40", "rendah", "menikah", "punya", "iya"],
    [">40", "rendah", "menikah", "tidak", "tidak"],
    ["31...40", "rendah", "menikah", "tidak", "iya"],
    ["<=30", "sedang", "single", "punya", "tidak"],
    ["<=30", "rendah", "menikah", "punya", "iya"],
    [">40", "sedang", "menikah", "punya", "iya"],
    ["<=30", "sedang", "menikah", "tidak", "iya"],
    ["31...40", "sedang", "single", "tidak", "iya"],
    ["31...40", "tinggi", "menikah", "punya", "iya"],
    [">40", "sedang", "single", "tidak", "tidak"],
], columns=["Umur", "Gaji", "Status", "Hutang", "Beli Laptop"])
uji_laptop = {"Umur": "<=30", "Gaji": "sedang", "Status": "menikah", "Hutang": "punya"}
display(data_laptop)
skor_laptop, posterior_laptop, hasil_laptop = klasifikasi_bayes(
    data_laptop, list(uji_laptop), "Beli Laptop", uji_laptop
)
