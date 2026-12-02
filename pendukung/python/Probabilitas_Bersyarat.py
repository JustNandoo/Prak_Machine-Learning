from IPython.display import display


from fractions import Fraction

import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 180)

def hitung_peluang(notasi, pembilang, penyebut):
    peluang = Fraction(int(pembilang), int(penyebut))
    return {
        "Notasi": notasi,
        "Perhitungan": f"{pembilang}/{penyebut}",
        "Pecahan": str(peluang),
        "Peluang": float(peluang),
        "Persentase": f"{float(peluang):.2%}",
    }

def peluang_dua_variabel(data):
    ab = int(data.loc["Ya", "Ya"])
    a_not_b = int(data.loc["Ya", "Tidak"])
    not_a_b = int(data.loc["Tidak", "Ya"])
    not_a_not_b = int(data.loc["Tidak", "Tidak"])
    a = ab + a_not_b
    not_a = not_a_b + not_a_not_b
    b = ab + not_a_b
    not_b = a_not_b + not_a_not_b
    return pd.DataFrame([
        hitung_peluang("P(A|B)", ab, b),
        hitung_peluang("P(~A|B)", not_a_b, b),
        hitung_peluang("P(A|~B)", a_not_b, not_b),
        hitung_peluang("P(~A|~B)", not_a_not_b, not_b),
        hitung_peluang("P(B|A)", ab, a),
        hitung_peluang("P(~B|A)", a_not_b, a),
        hitung_peluang("P(B|~A)", not_a_b, not_a),
        hitung_peluang("P(~B|~A)", not_a_not_b, not_a),
    ])


data_1 = pd.DataFrame([[20, 50], [20, 10]], index=["Ya", "Tidak"], columns=["Ya", "Tidak"])
data_1.index.name = "Sepak bola (A)"
data_1.columns.name = "Bola voli (B)"
display(data_1)
df_hasil_1 = peluang_dua_variabel(data_1)
display(df_hasil_1)


data_2 = pd.DataFrame([[6, 5], [2, 7]], index=["Ya", "Tidak"], columns=["Ya", "Tidak"])
data_2.index.name = "Sakit paru-paru (A)"
data_2.columns.name = "Merokok (B)"
display(data_2)
print(f"P(A=ya) = {data_2.loc['Ya'].sum() / data_2.to_numpy().sum():.2f}")
print(f"P(B=ya) = {data_2['Ya'].sum() / data_2.to_numpy().sum():.2f}")
df_hasil_2 = peluang_dua_variabel(data_2)
display(df_hasil_2)


data_3 = pd.DataFrame([
    ["A1", "B1", "Muda", "Kurang", 1, 1],
    ["A1", "B2", "Muda", "Rata-rata", 0, 5],
    ["A1", "B3", "Muda", "Berlebih", 1, 2],
    ["A2", "B1", "Tua", "Kurang", 1, 4],
    ["A2", "B2", "Tua", "Rata-rata", 1, 1],
    ["A2", "B3", "Tua", "Berlebih", 3, 0],
], columns=["A", "B", "Usia", "Berat Badan", "Ya", "Tidak"])
total_ya = int(data_3["Ya"].sum())
total_tidak = int(data_3["Tidak"].sum())
total_responden = total_ya + total_tidak
distribusi = data_3[["Usia", "Berat Badan"]].copy()
distribusi["P(Ai,Bj,C)"] = data_3["Ya"] / total_responden
distribusi["P(Ai,Bj,~C)"] = data_3["Tidak"] / total_responden
distribusi["P(Ai,Bj)"] = (data_3["Ya"] + data_3["Tidak"]) / total_responden
print(f"P(C) = {total_ya}/{total_responden} = {total_ya / total_responden:.2f}")
print(f"P(~C) = {total_tidak}/{total_responden} = {total_tidak / total_responden:.2f}")
display(distribusi)


hasil_3_status = []
for status, simbol, total in [("Ya", "C", total_ya), ("Tidak", "~C", total_tidak)]:
    for _, baris in data_3.iterrows():
        notasi = f"P({baris['A']},{baris['B']}|{simbol})"
        hasil_3_status.append(hitung_peluang(notasi, baris[status], total))
df_hasil_3_status = pd.DataFrame(hasil_3_status)
display(df_hasil_3_status)


hasil_3_profil = []
for _, baris in data_3.iterrows():
    total = int(baris["Ya"] + baris["Tidak"])
    kondisi = f"{baris['A']},{baris['B']}"
    hasil_3_profil.append(hitung_peluang(f"P(C|{kondisi})", baris["Ya"], total))
    hasil_3_profil.append(hitung_peluang(f"P(~C|{kondisi})", baris["Tidak"], total))
df_hasil_3_profil = pd.DataFrame(hasil_3_profil)
display(df_hasil_3_profil)


jumlah_peluang = sum(len(tabel) for tabel in [df_hasil_1, df_hasil_2, df_hasil_3_status, df_hasil_3_profil])
print("Total probabilitas yang dihitung:", jumlah_peluang)
print("Kasus 1: 8; kasus 2: 8; kasus 3 sudut pandang 1: 12; sudut pandang 2: 12.")
