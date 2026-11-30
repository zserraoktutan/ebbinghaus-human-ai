"""İnsan verisi: dışlama raporu, grup PSE'leri, H1-H3 ve cihaz kontrolü.

Kullanım (proje kök klasöründen):
    python analysis/stats_human.py data
    python analysis/stats_human.py data/sim --hepsi      # simüle veriyle deneme

<klasör> içinde PsychoPy'nin katılımcı CSV'leri olmalı. Fit'i fit_pse.py'nin
fonksiyonlarıyla kendisi yapar; önce fit_pse.py çalıştırmak gerekmez.

Çıktılar (<klasör>/sonuc/ içine):
    1_dislama.csv        katılımcı başına dikkat / zaman aşımı / dışlandı mı
    2_grup_pse.csv       koşul başına ortalama kayma, %95 bootstrap GA
    3_hipotezler.csv     H1, H2a, H2b, H3: istatistik, p, Holm, d_z, GA
    4_cihaz.csv          cihaz (L1/L2/L3) başına n, kare hızı, koşul ortalamaları
    5_tepki_suresi.csv   koşul x karşılaştırma düzeyi: katılımcı medyanlarının ortalaması
    sekil_RT.png         tepki süresi ~ karşılaştırma düzeyi (yedek şekil)
    katilimci_M.csv      katılımcı x koşul M tablosu (sansürlüler işaretli)
    sekil_A.png          M ~ log2(oran), yakın (çizgi) ve uzak (nokta)

M = PSE kayması (%) = (PSE - 1) x 100. Pozitif: merkez daire büyük görüldü.

Sansür politikası: PSE ölçüm aralığının dışında kalan koşul (fit sayı veremez)
sınır değere eşitlenir (<0.80 -> -20, >1.20 -> +20) ve işaretlenir. Hipotez
testleri ayrıca sansürlü değeri olan katılımcılar çıkarılarak da tekrarlanır
(duyarlılık analizi, 3_hipotezler.csv'de 'analiz' sütunu).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_pse  # noqa: E402

N_BOOT = 2000
SEED = 2026

# Gerçek deney adları ve simüle veri adları aynı anahtara eşlenir
ALIAS = {"single": "tek", "far0.4": "uzak_r0.4", "far2.0": "uzak_r2.0"}
NEAR = {"r0.4": 0.4, "r0.7": 0.7, "r1.0": 1.0, "r1.5": 1.5, "r2.0": 2.0}
ORDER = ["tek", "r0.4", "r0.7", "r1.0", "r1.5", "r2.0", "uzak_r0.4", "uzak_r2.0"]


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def boot_ci(x, rng, stat=np.mean):
    """Katılımcılar üzerinden yeniden örneklemeyle %95 yüzdelik GA."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    b = stat(x[idx], axis=1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def dz(x):
    x = np.asarray(x, float)
    return x.mean() / x.std(ddof=1) if len(x) > 1 and x.std(ddof=1) > 0 else np.nan


def holm(pvals):
    """Holm düzeltmesi; NaN'lar korunur."""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return out
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m, running = len(idx), 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def censored_value(s):
    """'<0.80' -> -20.0, '>1.20' -> +20.0"""
    return (float(s[1:]) - 1) * 100


# ---------------------------------------------------------------------------
# Adımlar
# ---------------------------------------------------------------------------
def build_M(per_pp):
    """katılımcı x koşul tablosu: M ve sansür bayrağı."""
    d = per_pp.copy()
    d["condition"] = d["condition"].replace(ALIAS)
    d["censored"] = d["censored"].fillna("").astype(str)
    d["sansur"] = d["censored"] != ""
    d["M"] = [censored_value(c) if z else float(v)
              for v, c, z in zip(d["pse_shift_pct"], d["censored"], d["sansur"])]
    M = d.pivot(index="participant", columns="condition", values="M")
    S = d.pivot(index="participant", columns="condition", values="sansur").fillna(False)
    cols = [c for c in ORDER if c in M.columns]
    return M[cols], S[cols].astype(bool)


def group_table(M, S, rng):
    rows = []
    for c in M.columns:
        v = M[c].dropna()
        lo, hi = boot_ci(v, rng)
        rows.append({"kosul": c, "n": len(v), "n_sansurlu": int(S[c].sum()),
                     "ort_M": v.mean(), "sd": v.std(ddof=1),
                     "ga95_alt": lo, "ga95_ust": hi})
    return pd.DataFrame(rows)


def slopes_H1(M):
    near = [c for c in NEAR if c in M.columns]
    x = np.log2([NEAR[c] for c in near])
    out = {}
    for pid, row in M[near].iterrows():
        ok = row.notna().to_numpy()
        if ok.sum() >= 2:
            out[pid] = np.polyfit(x[ok], row.to_numpy()[ok], 1)[0]
    return pd.Series(out, name="egim_H1")


def hypotheses(M, rng, label):
    rows = []

    # H1: eğim < 0 (tek yönlü)
    sl = slopes_H1(M)
    if len(sl) >= 2:
        t = stats.ttest_1samp(sl, 0, alternative="less")
        lo, hi = boot_ci(sl, rng)
        rows.append({"hipotez": "H1", "olcu": "M ~ log2(oran) eğimi (yakın 5 koşul)",
                     "beklenen": "< 0", "n": len(sl), "ort": sl.mean(),
                     "ga95_alt": lo, "ga95_ust": hi, "t": t.statistic, "df": len(sl) - 1,
                     "p": t.pvalue, "d_z": dz(sl)})

    # H2: yakın - uzak farkları (eşleştirilmiş, tek yönlü, Holm)
    h2 = []
    pairs = [("H2a", "r0.4", "uzak_r0.4", "M(r0.4) - M(uzak_r0.4)"),
             ("H2b", "uzak_r2.0", "r2.0", "M(uzak_r2.0) - M(r2.0)")]
    for name, a, b, desc in pairs:
        if a in M and b in M:
            diff = (M[a] - M[b]).dropna()
            if len(diff) >= 2:
                t = stats.ttest_1samp(diff, 0, alternative="greater")
                lo, hi = boot_ci(diff, rng)
                h2.append({"hipotez": name, "olcu": desc, "beklenen": "> 0", "n": len(diff),
                           "ort": diff.mean(), "ga95_alt": lo, "ga95_ust": hi,
                           "t": t.statistic, "df": len(diff) - 1, "p": t.pvalue,
                           "d_z": dz(diff)})
    for r, ph in zip(h2, holm([r["p"] for r in h2])):
        r["p_holm"] = ph
    rows += h2

    # H3: tek dairede kayma (iki yönlü, GA 0'ı içeriyor mu)
    if "tek" in M:
        v = M["tek"].dropna()
        if len(v) >= 2:
            t = stats.ttest_1samp(v, 0)
            lo, hi = boot_ci(v, rng)
            rows.append({"hipotez": "H3", "olcu": "M(tek)", "beklenen": "≈ 0 (GA 0'ı içerir)",
                         "n": len(v), "ort": v.mean(), "ga95_alt": lo, "ga95_ust": hi,
                         "t": t.statistic, "df": len(v) - 1, "p": t.pvalue, "d_z": dz(v)})

    out = pd.DataFrame(rows)
    out.insert(0, "analiz", label)
    return out


def device_table(raw, M):
    info = (raw.groupby("participant")
               .agg(cihaz=("cihaz", "first") if "cihaz" in raw else ("participant", lambda s: "?"),
                    kare_hizi=("frameRate", "first") if "frameRate" in raw else ("participant", lambda s: np.nan)))
    info = info.loc[info.index.isin(M.index)]
    sl = slopes_H1(M)
    j = M.join(info).join(sl)
    agg = j.groupby("cihaz").agg(n=("cihaz", "size"), kare_hizi=("kare_hizi", "mean"),
                                 **{f"M_{c}": (c, "mean") for c in M.columns},
                                 egim_H1=("egim_H1", "mean")).reset_index()
    # Cihazlar arası fark (eğim üzerinden, Welch); her cihazda >= 2 kişi gerekir
    groups = [g["egim_H1"].dropna() for _, g in j.groupby("cihaz")]
    groups = [g for g in groups if len(g) >= 2]
    test = None
    if len(groups) == 2:
        test = ("Welch t", stats.ttest_ind(*groups, equal_var=False))
    elif len(groups) > 2:
        test = ("Tek yönlü ANOVA", stats.f_oneway(*groups))
    return agg, test, info


def rt_summary(clean):
    """Katılımcı başına medyan RT (geçerli yanıtlar), sonra katılımcılar üzerinden ortalama."""
    d = clean.copy()
    d["condition"] = d["condition"].replace(ALIAS)
    pp = d.groupby(["participant", "condition", "comparison"])["rt"].median().reset_index()
    tab = (pp.groupby(["condition", "comparison"])["rt"]
             .agg(ort="mean", sd="std", n="size").reset_index())
    tab["ga95"] = 1.96 * tab["sd"] / np.sqrt(tab["n"])
    genel = d.groupby("participant")["rt"].median()
    return tab, genel


def plot_RT(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # En yavaş yanıt PSE'nin (algısal eşitliğin) olduğu yerde beklenir:
    # r0.4'te sağa (>1), r2.0'da sola (<1) kayar.
    show = [("tek", "#555", "o"), ("r0.4", "#1f4e79", "s"), ("r2.0", "#c55a11", "^")]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for c, col, mk in show:
        t = tab[tab["condition"] == c].sort_values("comparison")
        if len(t):
            ax.errorbar(t["comparison"], t["ort"], yerr=t["ga95"], marker=mk, color=col,
                        capsize=3, label=c)
    ax.axvline(1.0, color="#ccc", lw=0.8)
    ax.set_xlabel("karşılaştırma / merkez çap oranı")
    ax.set_ylabel("tepki süresi (s), katılımcı medyanlarının ort.")
    ax.set_title("Tepki süresi: en yavaş yanıt algısal eşitlikte")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_A(M, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    near = [c for c in NEAR if c in M.columns]
    x = np.log2([NEAR[c] for c in near])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for _, row in M[near].iterrows():
        ax.plot(x, row.to_numpy(), color="#999", lw=0.8, alpha=0.6)
    m = M[near].mean()
    se = M[near].std(ddof=1) / np.sqrt(M[near].notna().sum())
    ax.errorbar(x, m, yerr=1.96 * se, color="#1f4e79", marker="o", lw=2,
                capsize=3, label="yakın halkalar (ort. ± %95 GA)")
    for c, r, col in [("uzak_r0.4", 0.4, "#c55a11"), ("uzak_r2.0", 2.0, "#c55a11")]:
        if c in M:
            v = M[c].dropna()
            ax.errorbar(np.log2(r) + 0.06, v.mean(), yerr=1.96 * v.std(ddof=1) / np.sqrt(len(v)),
                        color=col, marker="s", capsize=3, ls="none",
                        label="uzak halkalar" if r == 0.4 else None)
    if "tek" in M:
        ax.axhline(M["tek"].mean(), color="#555", ls=":", lw=1, label="tek daire")
    ax.axhline(0, color="#ccc", lw=0.8)
    ax.set_xticks(x, [f"{NEAR[c]:g}" for c in near])
    ax.set_xlabel("halka / merkez çap oranı (log2 ekseni)")
    ax.set_ylabel("M = PSE kayması (%)")
    ax.set_title(f"İnsan, n = {len(M)}")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder = Path(args[0] if args else "data")
    out = folder / "sonuc"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    pd.set_option("display.width", 160)

    raw = fit_pse.load_folder(folder)
    clean, report = fit_pse.apply_exclusions(raw)
    if "--hepsi" in sys.argv:
        report["excluded"] = False
        clean = raw[(raw["condition"] != "catch") & ~raw["timeout"]
                    & (raw["rt"] >= fit_pse.MIN_RT)].copy()
    report.to_csv(out / "1_dislama.csv", index=False)
    print("=== 1. Dışlama raporu ===")
    print(report.round(3).to_string(index=False))
    print(f"Toplam {len(report)}, dışlanan {int(report['excluded'].sum())}, "
          f"analize giren {int((~report['excluded']).sum())}\n")
    if clean.empty:
        sys.exit("Analize kalan katılımcı yok.")

    per_pp = fit_pse.fit_all(clean)
    M, S = build_M(per_pp)
    Mout = M.round(2).astype(object)
    for c in M.columns:
        Mout[c] = [f"{v}*" if z else v for v, z in zip(Mout[c], S[c])]
    Mout.to_csv(out / "katilimci_M.csv")

    grp = group_table(M, S, rng)
    grp.to_csv(out / "2_grup_pse.csv", index=False)
    print("=== 2. Grup PSE kayması M (%), %95 bootstrap GA ===")
    print(grp.round(2).to_string(index=False))
    if S.any().any():
        print("Sansürlü (sınıra eşitlenen) değerler:",
              ", ".join(f"{p}/{c}" for p, c in S.stack()[S.stack()].index))
    print()

    hyp = [hypotheses(M, rng, "ana")]
    cens_pp = S.index[S.any(axis=1)]
    if len(cens_pp):
        hyp.append(hypotheses(M.drop(index=cens_pp), rng, "sansürlüler hariç"))
    hyp = pd.concat(hyp, ignore_index=True)
    hyp.to_csv(out / "3_hipotezler.csv", index=False)
    print("=== 3. Hipotezler ===")
    print(hyp.round(4).to_string(index=False))
    print()

    dev, test, _ = device_table(raw, M)
    dev.to_csv(out / "4_cihaz.csv", index=False)
    print("=== 4. Cihaz kontrolü ===")
    print(dev.round(2).to_string(index=False))
    if test:
        print(f"Cihazlar arası H1 eğimi farkı: {test[0]}, p = {test[1].pvalue:.3f}")
    else:
        print("Cihaz farkı testi için her cihazda en az 2 katılımcı gerekli; şimdilik yalnızca betimsel.")

    print("\n=== 5. Tepki süresi (s) ===")
    rt, genel = rt_summary(clean)
    rt.to_csv(out / "5_tepki_suresi.csv", index=False)
    print(f"Katılımcı medyanları: ort. {genel.mean():.3f} s, sd {genel.std():.3f}, "
          f"aralık {genel.min():.3f}-{genel.max():.3f}")
    print(rt.pivot(index="condition", columns="comparison", values="ort")
            .reindex([c for c in ORDER if c in set(rt["condition"])]).round(3).to_string())
    plot_RT(rt, out / "sekil_RT.png")

    plot_A(M, out / "sekil_A.png")
    print(f"\nÇıktılar: {out}/")


if __name__ == "__main__":
    main()
