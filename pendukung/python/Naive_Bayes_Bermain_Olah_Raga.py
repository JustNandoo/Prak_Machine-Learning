from IPython.display import display


from pathlib import Path

from fractions import Fraction

import pandas as pd

TARGET = "PlayTennis"
FITUR = ["Outlook", "Temperature", "Humidity", "Wind"]
KELAS = ["Yes", "No"]


direktori = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
lokasi_dataset = direktori / "data/play_tennis.csv"
if not lokasi_dataset.exists():
    lokasi_dataset = direktori / "M4_Naive_Bayes_Bermain_Olah_Raga/data/play_tennis.csv"
df = pd.read_csv(lokasi_dataset)
print("Jumlah data :", len(df))
display(df)


def hitung_prior(data):
    total = len(data)
    prior = {}
    for kelas in KELAS:
        jumlah = (data[TARGET] == kelas).sum()
        prior[kelas] = (jumlah, total)
    return prior


def tampilkan_prior(prior):
    for kelas, (jumlah, total) in prior.items():
        print(f"P(PlayTennis={kelas.lower()}) = {jumlah}/{total} = {jumlah / total:.4f}")


prior = hitung_prior(df)
tampilkan_prior(prior)


data_baru = {"Outlook": "Sunny", "Temperature": "Mild", "Humidity": "High", "Wind": "Strong"}

print("If (" + ") ^ (".join(f"{f}={v.lower()}" for f, v in data_baru.items()) + ") -> PlayTennis or not")


def hitung_likelihood(data, x):
    baris = []
    for kelas in KELAS:
        data_kelas = data[data[TARGET] == kelas]
        for fitur in FITUR:
            jumlah = (data_kelas[fitur] == x[fitur]).sum()
            baris.append({
                "Kelas": kelas,
                "Probabilitas": f"P({x[fitur].lower()}|{kelas.lower()})",
                "Pecahan": f"{jumlah}/{len(data_kelas)}",
                "Nilai": round(jumlah / len(data_kelas), 4),
            })
    return pd.DataFrame(baris)


display(hitung_likelihood(df, data_baru))


def naive_bayes(data, x):
    prior = hitung_prior(data)
    skor = {}
    for kelas in KELAS:
        data_kelas = data[data[TARGET] == kelas]
        n_kelas = len(data_kelas)
        jumlah_prior, total = prior[kelas]
        pembilang = [(data_kelas[f] == x[f]).sum() for f in FITUR]

        nilai = Fraction(jumlah_prior, total)
        for p in pembilang:
            nilai *= Fraction(p, n_kelas)
        skor[kelas] = nilai

        k = kelas.lower()
        print(f"P({k}) " + " ".join(f"P({x[f].lower()}|{k})" for f in FITUR))
        print(f"= {jumlah_prior}/{total} x " + " x ".join(f"{p}/{n_kelas}" for p in pembilang))
        print(f"= ({'x'.join(str(p) for p in pembilang)}) x 1/({total} x {n_kelas}^3)")
        print(f"= {float(nilai):.6f}")
        print()

    hasil = max(skor, key=skor.get)
    print(f"Yes = {float(skor['Yes']):.6f}   No = {float(skor['No']):.6f}")
    print("Hasil :", "Play tennis" if hasil == "Yes" else "Not play tennis")
    return skor, hasil


skor_awal, hasil_awal = naive_bayes(df, data_baru)


def tambah_data(data, x, label):
    hari = f"D{len(data) + 1}"
    baris_baru = pd.DataFrame([{"Day": hari, **x, TARGET: label}])
    return pd.concat([data, baris_baru], ignore_index=True)


df_learner_1 = tambah_data(df, data_baru, "Yes")
display(df_learner_1.tail(3))


tampilkan_prior(hitung_prior(df_learner_1))


display(hitung_likelihood(df_learner_1, data_baru))


skor_learner_1, hasil_learner_1 = naive_bayes(df_learner_1, data_baru)


df_learner_2 = tambah_data(df_learner_1, data_baru, "Yes")
display(df_learner_2.tail(3))


skor_learner_2, hasil_learner_2 = naive_bayes(df_learner_2, data_baru)


def ringkasan(nama, data, skor, hasil):
    total = skor["Yes"] + skor["No"]
    return {
        "Tahap": nama,
        "Jumlah Data": len(data),
        "Yes": round(float(skor["Yes"]), 6),
        "No": round(float(skor["No"]), 6),
        "P(yes|X)": f"{float(skor['Yes'] / total):.2%}",
        "Hasil": hasil,
    }


display(pd.DataFrame([
    ringkasan("Awal (D1-D14)", df, skor_awal, hasil_awal),
    ringkasan("Learner + D15", df_learner_1, skor_learner_1, hasil_learner_1),
    ringkasan("Learner + D15, D16", df_learner_2, skor_learner_2, hasil_learner_2),
]))
