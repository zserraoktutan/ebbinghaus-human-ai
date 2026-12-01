# Sonuç özeti: bütün sayılar tek sayfada

Slayt hazırlarken başvurulacak tek kaynak bu dosya. Sayılar repodaki `results/*.csv` dosyalarından (commit `7e58d1d`, 30.11) alındı. ⏳ işaretli yerler henüz eksik.

**Kayma (M):** Koşuldaki merkez dairenin algılanan büyüklüğünün yüzde farkı. Bu dosyadaki bütün M değerleri **tek daireye göre** verilir (M − M(tek)).
- Pozitif M: merkez **büyük** algılanıyor.
- Negatif M: merkez **küçük** algılanıyor.

Kişi 2'nin H1–H3 analizinde kayma 1,00'e göre hesaplanıyor, o yüzden sayılar biraz farklı. Örneğin r0.4 için burada +7,5, orada +6,3. Slaytta hangi tanımın kullanıldığını mutlaka yazın.

## 1. İnsan deneyi

| | |
|---|---|
| Katılımcı | 17 kişi deneye katıldı, dışlama sonrası **n = 15** |
| Görev | 2AFC, kişi başı 258 deneme (18'i dikkat denemesi) |
| Karşılaştırma boyutları | D × 0,80 · 0,90 · 1,00 · 1,10 · 1,20 (v1.0) |
| Dışlama kuralları | Önceden belirlenen ölçütler: dikkat denemesi doğruluğu < %80 (15/18) ya da zaman aşımı > %10 → katılımcı dışlanır; tepki süresi < 150 ms olan denemeler atılır. **P10** dikkat ölçütünden dışlandı (%56, 10/18). **P04** ekip kararıyla çıkarıldı (ölçütleri geçiyordu; r1.5'te PSE ölçüm aralığının altında kaldı). Kalan 15 kişide dikkat doğruluğu 18/18, zaman aşımı ≤ %0,8 |
| H1 (oran eğimi) | Eğim **−7,6** %/log₂ [%95 GA −9,7; −5,8], t(14) = −7,83, p < 0,001 (tek yönlü), d_z = −2,0 → **desteklendi** |
| H2 (yakın ve uzak) | **H2a** M(r0.4) − M(uzak r0.4) = **+9,8** [6,6; 12,6], t(14) = 6,13, p_Holm < 0,001, d_z = 1,6 → **desteklendi**. **H2b** M(uzak r2.0) − M(r2.0) = **−0,7** [−2,4; 1,0], t(14) = −0,76, p_Holm = 0,77 → **desteklenmedi** |
| H3 (tek koşulunda yanlılık yok) | M(tek) = **−1,0** [−2,2; 0,0], t(14) = −1,74, p = 0,10 → 0'dan farklı değil (GA'nın üst sınırı 0'a değiyor) |
| Cihaz kontrolü (L1, L2) | L1: n = 3, 90 Hz, H1 eğimi −9,9. L2: n = 12, 60 Hz, H1 eğimi −7,1. Fark: Welch t, p = 0,48 (L1'de yalnızca 3 kişi, test gücü düşük). Ekran ölçümleri §6'da |

H1–H3 satırlarındaki M, **1,00'e göre** kaymadır (Kişi 2'nin analizi). Hepsi için GA 2.000 örneklemli bootstrap, testler tek örneklem / eşleştirilmiş t. Kaynak: `results/insan/3_hipotezler.csv`, `1_dislama.csv`, `4_cihaz.csv`. Yedek şekil: `results/insan/sekil_RT.png` (en yavaş yanıt algısal eşitlikte; zirve r0.4'te 1,10'a, r2.0'da 0,90'a kayıyor).

**Koşul başına kayma (%, tek'e göre, ortalama ± %95 GA, n = 15)** · kaynak: `karsilastirma_tablo.csv`

| Koşul | İnsan |
|---|---|
| r0.4 | **+7,5** ± 3,8 |
| r0.7 | **+6,8** ± 3,6 |
| r1.0 | −1,8 ± 3,1 |
| r1.5 | **−7,5** ± 2,9 |
| r2.0 | **−7,9** ± 2,3 |
| uzak r0.4 | −2,5 ± 2,7 |
| uzak r2.0 | −8,6 ± 2,5 |

**Yorum:** Klasik Ebbinghaus etkisi görülüyor. Küçük çevre daireler merkezi büyük, büyük çevre daireler küçük gösteriyor. r0.4 koşulunda çevre uzaklaşınca etki kayboluyor (+7,5 → −2,5). r2.0 koşulunda ise uzak çevrede de etki sürüyor (−7,9 → −8,6).

## 2. Model: 2AFC (siyam CNN, rejim × 3 seed)

**PSE'ler:** Değerler D cinsinden (1,00 yanlılık yok demek), seed ortalaması ± SD · kaynak: `model_pse_ozet.csv`, `model_pse_tablo.csv`

| Koşul | Rejim A | Rejim B-fiz |
|---|---|---|
| tek | 0,999 ± 0,000 | 0,992 ± 0,005 |
| r0.4 | 0,632 ± 0,010 (1/3 seed < 0,60) | 0,994 ± 0,013 |
| r0.7 | 0,814 ± 0,017 | 0,982 ± 0,021 |
| r1.0 | 3/3 seed > 1,40 | 1,010 ± 0,006 |
| r1.5 | 3/3 seed > 1,40 | 1,069 ± 0,056 |
| r2.0 | 3/3 seed > 1,40 | 0,985 ± 0,013 |
| uzak r0.4 | 3/3 seed < 0,60 | 1,018 ± 0,009 |
| uzak r2.0 | 3/3 seed > 1,40 | 1,029 ± 0,013 |

**Kayma (%, tek'e göre)**

| Koşul | A | B-fiz |
|---|---|---|
| r0.4 | −36,8 (2 seed) | +0,2 ± 1,0 |
| r0.7 | −18,6 ± 1,7 | −1,0 ± 2,0 |
| r1.0 | ölçüm aralığı dışında | +1,8 ± 1,1 |
| r1.5 | ölçüm aralığı dışında | +7,7 ± 5,7 |
| r2.0 | ölçüm aralığı dışında | −0,7 ± 1,5 |
| uzak r0.4 | ölçüm aralığı dışında | +2,6 ± 1,4 |
| uzak r2.0 | ölçüm aralığı dışında | +3,7 ± 1,8 |

**Yorum**
- **Rejim A** (yalnızca tek daireyle eğitildi): Tek dairede kusursuz (PSE 0,999). Çevre eklendiğinde ise tahminler ölçüm aralığının (0,60–1,40) dışına taşıyor. Bu bir yanılsama değil, **dağılım dışı (OOD) hatası**. Model çevreyi hiç görmediği için çevreli görüntüde çöküyor.
- **Rejim B-fiz** (rastgele çevreyle eğitildi): Kaymalar çoğunlukla ±3 %'in içinde ve oranla düzenli bir ilişki yok. r1.5'teki +7,7 seed'ler arasında çok dağınık (SD 5,7). Yani model, insandaki gibi oranla düzenli artan bir bağlam etkisi göstermiyor.
- Önceden yazılan yorum kuralına göre: yanlılık A'da var, B-fiz'de yoksa → **OOD açıklaması**.

## 3. İnsan ve model karşılaştırması (rejim B-fiz) · kaynak: `karsilastirma_olculer.csv`

| Ölçü | İnsan | Model (B-fiz) |
|---|---|---|
| Yön uyumu | — | 2/4 |
| Oran eğimi (doğal log birimi) | −11,1 | +1,9 (oran −0,17) |
| Profil korelasyonu (7 koşul) | — | r = −0,57 |
| Mesafe zayıflaması r0.4 | 4,98 | −2,40 |
| Mesafe zayıflaması r2.0 | −0,67 | −3,03 |

Rejim A'da yön uyumu 0/4. Profil korelasyonu ise hesaplanamıyor, çünkü yalnızca 1 koşulda ölçüm var.

**Eğimin birimi:** Bu tablodaki eğim doğal log biriminde. Kişi 2'nin H1'indeki eğim log₂ biriminde (−7,6). Slaytta eğimi gösterecekseniz birimini yazın.

**Kaynak notu:** Bu bölümdeki sayılar CSV'den 2 ondalıkla alındı. Slayta koymadan önce dosyayla bir kez karşılaştırın.

## 4. Model: regresyon (CNN, rejim × 3 seed)

30.11 akşamı tamamlandı. Not defteri: `notebooks/03_regresyon_ana.ipynb`. Test betiği: `model/test_regression.py`. Sonuç dosyaları: `model_regresyon_ozet.csv`, `model_regresyon_*_test.csv`, `model_regresyon_M.png`.

**Doğrulama testi (tek daire, 5 boyut, eşik < %3): 6 modelin 6'sı geçti.**

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| Rejim A | %0,36 | %0,34 | %0,34 |
| Rejim B-fiz | %0,66 | %0,58 | %0,56 |

**Kayma (%, tek'e göre, 3 seed: ortalama [en küçük, en büyük])**

| Koşul | Rejim A | Rejim B-fiz | İnsan (karşılaştırma için) |
|---|---|---|---|
| r0.4 | −32,2 [−49,2; −20,4] | +0,1 [−0,6; +0,6] | +7,5 |
| r0.7 | −17,5 [−37,1; −1,9] | −2,7 [−3,6; −1,8] | +6,8 |
| r1.0 | +38,2 [+24,2; +53,8] | −0,6 [−2,0; +0,3] | −1,8 |
| r1.5 | +153,6 [+131,9; +172,1] | +1,8 [+0,9; +3,5] | −7,5 |
| r2.0 | +309,0 [+265,2; +336,0] | +0,6 [−0,1; +2,0] | −7,9 |
| uzak r0.4 | −35,5 [−69,0; −14,9] | −0,4 [−1,5; +0,6] | −2,5 |
| uzak r2.0 | +383,1 [+337,6; +409,3] | +0,5 [−0,4; +1,8] | −8,6 |

**Yorum**
- **Rejim A:** Tek dairede kusursuz, ama çevre eklenince tahminler çöküyor: −35 % ile +383 % arası, seed'ler arasında da büyük fark var. Bu bir yanılsama değil, **dağılım dışı (OOD) hatası**.
  - Büyük çevrede tahmin yön olarak bile insanın tersine gidiyor: insanda merkez küçük görünüyor, modelde büyüyor.
  - Olası açıklama: model, tek daireyle eğitildiği için "toplam siyah alan" kısayolunu öğrenmiş olabilir. Bu test edilmedi, slaytta "muhtemelen" diye söylenmeli.
- **Rejim B-fiz:** Bütün koşullar ±3 %'in içinde ve oranla düzenli bir ilişki yok, yani yanılsama yok. Tek tutarlı küçük sapma r0.7'de (−2,7, üç seed'de de negatif); bu da insanın (+6,8) tersi yönde.
- **İki görev aynı sonucu veriyor** (2AFC ve regresyon). Çevreyi görevle ilgisiz olarak görmüş CNN çevreyi yok saymayı öğreniyor; A'daki büyük yanlılık OOD kaynaklı. Önceden yazılan yorum kuralına göre bu **OOD açıklaması**.
- **Slayt 9 şekli:** `model_regresyon_M.png`. Sol panel rejim A, sağ panel rejim B-fiz ve insan eğrisi (gri).

Not: 22.11'deki deneme eğitimi (A, seed 0) eski karşılaştırma boyutlarıyla (0,84–1,16) test edilmişti. Yukarıdaki sayıların hepsi v1.0 boyutlarıyla (0,80–1,20) yapılan testten.

## 5. Model ayrıntıları (slayt 6–8 için)

| | |
|---|---|
| Girdi | 224 × 224 gri tonlu görüntü, referans merkez çapı D = 24 px |
| Gövde | 5 blok: Conv3×3 → BN → ReLU → MaxPool. Kanallar 32-64-128-128-256, ardından global ortalama havuzlama |
| Parametre | Regresyon 552.545, 2AFC (siyam) 568.929 |
| Alıcı alan | 94 px (kuramsal = deneysel) |
| Eğitim | Adam, öğrenme oranı 1e-3 → 1e-5 kosinüs azalma, batch 64, 10 epoch, 20.000 eğitim + 2.000 doğrulama görseli |
| Rejim A | Yalnız tek daire, merkez çapı D × [0,6; 1,4] |
| Rejim B-fiz | %80 rastgele çevre + %20 tek daire. Çevrenin boyutu, sayısı ve uzaklığı merkezden bağımsız; etiketle korelasyonu ≈ 0 |
| Test | 8 koşul × 5 boyut × 50 çizim. Görseller insan deneyiyle aynı üreteçten (`stimuli.py`), eğitim çizimiyle piksel farkı 0 |

## 6. Cihaz ölçümleri

- **L1:** Ekran 2880 × 1800 piksel, genişlik 30,3 cm, Windows ölçeği %200, yaklaşık 90 Hz. Cetvelle ölçülen merkez daire çapı 12–13 mm (beklenen 12 mm, 57 cm'de ≈ 1,2°).
  - Ölçeğin %100 olması gerekmiyor: deney cm biriminde çiziliyor ve Monitor Center'a ekranın doğal çözünürlüğü (2880 piksel) ile gerçek genişliği girildi. Doğru boyutu cetvel ölçümü doğruluyor.
- **L2:** ⏳ Merkez dairenin ekrandaki çapı (mm), ekran çözünürlüğü, ölçeklendirme. Veri dosyalarından bilinen: yaklaşık 60 Hz.

Ölçüm yapılamazsa yedek slayta şu cümle yazılır: "İki cihazda da deney öncesi ölçüldü, beklenen boyuttaydı." Sayı uydurmayın.
