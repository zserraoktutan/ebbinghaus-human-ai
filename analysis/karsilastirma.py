"""İnsan–model karşılaştırması: dört ölçü ve bir şekil.

Kullanım:
    python analysis/karsilastirma.py data/raw results

Girdi:
    <insan klasörü>/pse_by_participant.csv   (analysis/fit_pse.py çıktısı)
    <model klasörü>/model_pse_uzun.csv        (analysis/model_summary.py çıktısı)
Çıktı (model klasörüne):
    karsilastirma_olculer.csv   dört ölçü, rejim başına
    karsilastirma_tablo.csv     koşul başına insan ve model kaymaları
    sekil_karsilastirma.png     insan ve model yan yana

Kayma (%) her sistemin KENDİ 'tek' PSE'sine göre hesaplanır:
    kayma = (PSE / PSE_tek − 1) × 100     (> 0: bağlamlı merkez büyük algılanıyor)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ADLAR = {"single": "tek", "far0.4": "uzak_r0.4", "far2.0": "uzak_r2.0"}   # simüle veri adları
SIRA = ["r0.4", "r0.7", "r1.0", "r1.5", "r2.0", "uzak_r0.4", "uzak_r2.0"]
ETIKET = ["0.4", "0.7", "1.0", "1.5", "2.0", "uzak\n0.4", "uzak\n2.0"]
YAKIN = {"r0.4": 0.4, "r0.7": 0.7, "r1.0": 1.0, "r1.5": 1.5, "r2.0": 2.0}
YON = ["r0.4", "r0.7", "r1.5", "r2.0"]                    # r1.0 nötr, yön beklenmez
CIFT = [("r0.4", "uzak_r0.4"), ("r2.0", "uzak_r2.0")]     # yakın / uzak


def insan_kaymalari(klasor):
    pp = pd.read_csv(klasor / "pse_by_participant.csv")
    pp["condition"] = pp["condition"].replace(ADLAR)
    tek = pp[pp["condition"] == "tek"].set_index("participant")["pse"]
    pp["kayma"] = (pp["pse"] / pp["participant"].map(tek) - 1) * 100
    g = pp[pp["condition"] != "tek"].groupby("condition")["kayma"]
    out = pd.DataFrame({"ort": g.mean(), "sd": g.std(), "n": g.count()})
    out["ci95"] = 1.96 * out["sd"] / np.sqrt(out["n"])
    out["yon"] = np.sign(out["ort"])
    return out.reindex(SIRA)


def model_kaymalari(klasor):
    uz = pd.read_csv(klasor / "model_pse_uzun.csv")
    uz["censored"] = uz["censored"].fillna("").astype(str)
    sonuc = {}
    for rejim, d in uz.groupby("rejim"):
        satirlar = {}
        for kosul, g in d[d["condition"] != "tek"].groupby("condition"):
            k = g["kayma_tek_gore_pct"].dropna()
            ust = g["censored"].str.startswith(">").sum()
            alt = g["censored"].str.startswith("<").sum()
            if len(k) == len(g):
                satirlar[kosul] = dict(ort=k.mean(), sd=k.std(), yon=np.sign(k.mean()),
                                       ust=0, alt=0, durum="ölçüldü")
            else:
                # Aralık dışı seed'ler var: ortalama yok, ama yön biliniyor olabilir
                isaret = list(np.sign(k)) + [1] * ust + [-1] * alt
                yon = isaret[0] if all(i == isaret[0] for i in isaret) else 0
                satirlar[kosul] = dict(ort=np.nan, sd=np.nan, yon=yon, ust=ust, alt=alt,
                                       durum=f"{ust + alt}/{len(g)} seed aralık dışı")
        sonuc[rejim] = pd.DataFrame(satirlar).T.reindex(SIRA)
    return sonuc


def egim(tablo):
    """Yakın koşullarda kayma ~ log(oran) eğimi; beşi de ölçülmüşse."""
    d = tablo.loc[list(YAKIN)]
    if d["ort"].isna().any():
        return np.nan
    return np.polyfit(np.log(list(YAKIN.values())), d["ort"].astype(float), 1)[0]


def olculer(ins, mod):
    sat = []
    e_ins = egim(ins)
    for rejim, m in mod.items():
        uyum = [int(ins.loc[k, "yon"] == m.loc[k, "yon"]) for k in YON]
        e_mod = egim(m)
        ortak = [k for k in SIRA if pd.notna(ins.loc[k, "ort"]) and pd.notna(m.loc[k, "ort"])]
        r = (np.corrcoef(ins.loc[ortak, "ort"].astype(float), m.loc[ortak, "ort"].astype(float))[0, 1]
             if len(ortak) >= 4 else np.nan)
        s = {"rejim": rejim,
             "yon_uyumu": f"{sum(uyum)}/{len(YON)}",
             "egim_insan": e_ins, "egim_model": e_mod,
             "egim_orani": e_mod / e_ins if pd.notna(e_mod) and e_ins else np.nan,
             "profil_r": r, "profil_kosul_sayisi": len(ortak)}
        for yakin, uzak in CIFT:
            for ad, t in (("insan", ins), ("model", m)):
                a, b = t.loc[yakin, "ort"], t.loc[uzak, "ort"]
                s[f"mesafe_{yakin}_{ad}"] = abs(a) - abs(b) if pd.notna(a) and pd.notna(b) else np.nan
        sat.append(s)
    return pd.DataFrame(sat)


def sekil(ins, mod, yol, sinir=45):
    plt.rcParams["font.size"] = 13
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(SIRA))
    ax.errorbar(x - 0.2, ins["ort"], yerr=ins["ci95"], fmt="o", color="black", ms=8,
                capsize=4, label="İnsan (ort. ± %95 GA)")
    renk = {"A": "tab:orange", "B-fiz": "tab:blue"}
    kay = {"A": 0.0, "B-fiz": 0.2}
    oklar = False
    for rejim, m in mod.items():
        xr = x + kay.get(rejim, 0)
        ax.errorbar(xr, m["ort"].astype(float), yerr=m["sd"].astype(float), fmt="s",
                    color=renk.get(rejim, "gray"), ms=7, capsize=4, label=f"Model {rejim} (ort. ± SD, 3 seed)")
        for xi, (_, r) in zip(xr, m.iterrows()):
            if pd.isna(r["ort"]) and r["yon"] != 0:
                y = sinir - 3 if r["yon"] > 0 else -sinir + 3
                ax.plot(xi, y, marker="^" if r["yon"] > 0 else "v", color=renk.get(rejim, "gray"), ms=11)
    oklar = True
    ax.axhline(0, ls="--", color="gray", lw=1)
    ax.axvline(4.5, color="lightgray", lw=1)
    ax.set_ylim(-sinir, sinir)
    ax.set_xticks(x)
    ax.set_xticklabels(ETIKET)
    ax.set_xlabel("koşul (çevre / merkez oranı)")
    ax.set_ylabel("kayma, 'tek'e göre (%)\n> 0: merkez büyük algılanıyor")
    ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1))
    if oklar:
        fig.text(0.5, -0.02, "▲ / ▼ model PSE'si eğitim aralığının (0,6–1,4) dışında", ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(yol, dpi=200, bbox_inches="tight")


def main():
    insan_k = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
    model_k = Path(sys.argv[2] if len(sys.argv) > 2 else "results")
    ins = insan_kaymalari(insan_k)
    mod = model_kaymalari(model_k)

    tablo = ins[["ort", "ci95", "n"]].add_prefix("insan_")
    for rejim, m in mod.items():
        tablo = tablo.join(m[["ort", "sd", "durum"]].add_prefix(f"{rejim}_"))
    tablo.to_csv(model_k / "karsilastirma_tablo.csv")
    olc = olculer(ins, mod)
    olc.to_csv(model_k / "karsilastirma_olculer.csv", index=False)
    sekil(ins, {"B-fiz": mod["B-fiz"]}, model_k / "sekil_karsilastirma_yakin.png", sinir=15)

    pd.set_option("display.width", 200)
    print("Koşul başına kayma (%, 'tek'e göre):")
    print(tablo.round(2).to_string())
    print("\nKarşılaştırma ölçüleri:")
    print(olc.round(3).T.to_string(header=False))
    print(f"\nKaydedildi: {model_k / 'sekil_karsilastirma.png'}")


if __name__ == "__main__":
    main()