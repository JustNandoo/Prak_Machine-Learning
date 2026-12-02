from IPython.display import display


import pandas as pd

dtTraining = pd.DataFrame(
    [
        ['D1', 'Cerah', 'Normal', 'Pelan',   'Ya'],
        ['D2', 'Cerah', 'Normal', 'Pelan',   'Ya'],
        ['D3', 'Hujan', 'Tinggi', 'Pelan',   'Tidak'],
        ['D4', 'Cerah', 'Normal', 'Kencang', 'Ya'],
        ['D5', 'Hujan', 'Tinggi', 'Kencang', 'Tidak'],
        ['D6', 'Cerah', 'Normal', 'Pelan',   'Ya'],
    ],
    columns=['Day', 'Cuaca', 'Temperatur', 'Kecepatan Angin', 'Berolah-raga']
)

display(dtTraining)


kolom   = list(dtTraining.columns)
key     = kolom[0]
atribut = kolom[1:-1]
target  = kolom[-1]
nData   = len(dtTraining)

print('Key     :', key)
print('Attribut:', atribut)
print('Target  :', target)
print('nData   :', nData)


instance = list(dict.fromkeys(dtTraining[target]))

for a in atribut + [target]:
    print(f'{a:16s} = {sorted(set(dtTraining[a]))}')


dataH = {k: dtTraining[dtTraining[target] == k].reset_index(drop=True) for k in instance}

for k, sub in dataH.items():
    print(f'Keputusan = {k}')
    display(sub)


def cek_konsisten(sub):
    return [a for a in atribut if sub[a].nunique() == 1]


def cek_bias(df):
    kunci = df.groupby(atribut, observed=True)[target].nunique()
    return kunci[kunci > 1]


for k, sub in dataH.items():
    print(f'{k:6s} -> attribut seragam: {cek_konsisten(sub)}')

print('\nData bias:', 'tidak ada' if cek_bias(dtTraining).empty else 'ADA')


def find_s(sub, jejak=False):
    h = list(sub.iloc[0][atribut])
    if jejak:
        print(f'  {sub.iloc[0][key]} : {tulis(h)}')
    for _, baris in sub.iloc[1:].iterrows():
        h = [hi if hi == baris[a] else '*' for hi, a in zip(h, atribut)]
        if jejak:
            print(f'  {baris[key]} : {tulis(h)}')
    return h


def tulis(h, keputusan=None):
    teks = 'H(' + ', '.join(h) + ')'
    return teks if keputusan is None else f'{teks} = {keputusan}'


hipotesa = {}

for k in instance:
    print(f'Keputusan = {k}')
    hipotesa[k] = find_s(dataH[k], jejak=True)


for k, h in hipotesa.items():
    print(tulis(h, k))

display(pd.DataFrame([h + [k] for k, h in hipotesa.items()], columns=atribut + [target]))


def cocok(h, query):
    return all(hi == q or '*' in (hi, q) for hi, q in zip(h, query))


def prediksi(query):
    kandidat = [k for k, h in hipotesa.items() if cocok(h, query)]
    if len(kandidat) == 1:
        return kandidat[0]
    return 'Ambigu' if kandidat else 'Tidak diketahui'


soal = {
    'Ketika cuaca cerah, apakah akan berolah-raga?':                      ['Cerah', '*', '*'],
    'Ketika cuaca cerah dan temperatur normal, apakah akan berolah-raga?': ['Cerah', 'Normal', '*'],
}

for pertanyaan, query in soal.items():
    print(f'{pertanyaan}\n  {tulis(query)} -> {prediksi(query)}\n')
