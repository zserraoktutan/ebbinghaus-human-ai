"""2AFC model PSE'leri: rejim A ve B-fiz, seed başına (eğitim aralığı 0,6–1,4).

Kullanım:  python analysis/sekil_2afc.py results
Girdi:     <klasör>/model_pse_uzun.csv   (analysis/model_summary.py çıktısı)
Çıktı:     <klasör>/sekil_2afc_pse.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

KLASOR = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
SIRA = ["tek", "r0.4", "r0.7", "r1.0", "r1.5", "r2.0", "uzak_r0.4", "uzak_r2.0"]
ETIKET = ["tek", "0.4", "0.7", "1.0", "1.5", "2.0", "uzak\n0.4", "uzak\n2.0"]
ALT, UST = 0.6, 1.4          # modelin eğitim aralığı = test aralığı

plt.rcParams["font.size"] = 13
uz = pd.read_csv(KLASOR / "model_pse_uzun.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, rejim, baslik in zip(axes, ["A", "B-fiz"],
                             ["Rejim A: yalnızca tek daire", "Rejim B-fiz: çevreli, çevre görevle ilgisiz"]):
    d = uz[uz["rejim"] == rejim]
    for i, kosul in enumerate(SIRA):
        g = d[d["condition"] == kosul].sort_values("seed")
        for j, (_, r) in enumerate(g.iterrows()):
            x = i + (j - 1) * 0.15                      # üç seed yan yana
            sansur = str(r["censored"]) if pd.notna(r["censored"]) else ""
            if sansur.startswith(">"):
                ax.plot(x, UST, marker="^", color="tab:red", ms=9)
            elif sansur.startswith("<"):
                ax.plot(x, ALT, marker="v", color="tab:red", ms=9)
            else:
                ax.plot(x, r["pse"], "o", color="tab:blue", ms=7, alpha=0.85)
        olculen = g["pse"].dropna()
        if len(g) and len(olculen) == len(g):          # üç seed de ölçülebildiyse ortalama
            ax.plot([i - 0.3, i + 0.3], [olculen.mean()] * 2, color="black", lw=2.5)
    ax.axhline(1.0, ls="--", color="gray", lw=1)
    ax.axvline(5.5, color="lightgray", lw=1)            # yakın | uzak ayrımı
    ax.set_xticks(range(len(SIRA)))
    ax.set_xticklabels(ETIKET)
    ax.set_xlabel("koşul (çevre / merkez oranı)")
    ax.set_title(baslik)

axes[0].set_ylabel("PSE (karşılaştırma / D)\n> 1: merkez büyük algılanıyor")
axes[0].set_ylim(ALT - 0.05, UST + 0.05)
fig.text(0.5, -0.03, "● seed başına PSE    — üç seed'in ortalaması    "
         "▲ / ▼ eğitim aralığının (0,6–1,4) dışında", ha="center", fontsize=11)
plt.tight_layout()
cikti = KLASOR / "sekil_2afc_pse.png"
plt.savefig(cikti, dpi=200, bbox_inches="tight")
print("Kaydedildi:", cikti)