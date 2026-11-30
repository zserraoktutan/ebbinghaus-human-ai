"""Regresyon modeli testi: 8 koşul × 5 karşılaştırma boyutu × n çizim.

Her hücrede bağlamlı merkez D × c çapında çizilir (çevre referans çapa, D'ye göre
sabit kalır) ve model merkez çapını tahmin eder (birim: D).

Hücre başına yanılsama: M_hücre = (ortalama tahmin / c − 1) × 100   (%)
Koşul başına ana ölçü:  M       = M_hücre, c = 1.00'da (referans merkez)
                        M_oran  = 5 boyutun M_hücre ortalaması (etki oransal mı?)
                        M_düz   = M − M(tek)   (bağlamsız yanlılık çıkarılmış)

Görseller test_2afc.order_test ile aynı yoldan üretilir (stimuli.draw_config,
rastgele dönüş ve ±MAX_SHIFT kayma, sabit seed).
"""
import numpy as np
import torch

import stimuli as st
from model import data


@torch.no_grad()
def regression_test(model, n_per_cell=50, seed=2026, comparisons=None):
    """Döndürür: satır listesi (condition, comparison, pred_mean, pred_sd, n, M_cell)."""
    cs = st.COMPARISON if comparisons is None else comparisons
    device = next(model.parameters()).device
    model.eval()
    rng = np.random.default_rng(seed)
    D, s = data.D, data.MAX_SHIFT
    rows = []
    for name, r, g in st.condition_list():
        for c in cs:
            xs = []
            for _ in range(n_per_cell):
                rot = rng.uniform(0, 2 * np.pi)
                sh = tuple(rng.uniform(-s, s, size=2))
                img = st.draw_config(data.CANVAS, D * c, ratio=r, gap=g, ref_d=D,
                                     rotation=rot, shift=sh)
                xs.append(data.to_array(img)[None])
            x = torch.from_numpy(np.stack(xs)).to(device)
            p = model(x).float().cpu().numpy()
            rows.append(dict(condition=name, comparison=float(c),
                             pred_mean=float(p.mean()), pred_sd=float(p.std()),
                             n=int(p.size), M_cell=float((p.mean() / c - 1) * 100)))
    return rows


def summarize(rows):
    """Koşul başına M, M_oran ve M_düz. Döndürür: {koşul: dict}."""
    by = {}
    for r in rows:
        by.setdefault(r["condition"], []).append(r)
    out = {}
    for name, rs in by.items():
        ref = min(rs, key=lambda r: abs(r["comparison"] - 1.0))
        out[name] = dict(M=ref["M_cell"], M_oran=float(np.mean([r["M_cell"] for r in rs])))
    m_tek = out["tek"]["M"]
    for v in out.values():
        v["M_duz"] = v["M"] - m_tek
    return out
