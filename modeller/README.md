# Eğitilmiş modeller

Sunumdaki ve `results/` klasöründeki bütün sonuçlar bu ağırlıklardan üretildi. Her dosya yaklaşık 2 MB.

| Klasör | İçerik | Epoch |
| --- | --- | --- |
| `modeller/` | 2 görev (regresyon, 2AFC) × 2 rejim (A, B-fiz) × 3 seed = 12 model | 10 |
| `modeller/epoch20/` | B-fiz, 2 görev × 3 seed = 6 model | 20 |

`epoch20/` içindeki dosyaların adları ana klasördekilerle aynı. Aynı klasöre kopyalamayın, yoksa 10 epoch modellerinin üzerine yazılır.

Her dosyada `state_dict` ile birlikte seçilen epoch, doğrulama kaybı (`val_mse` ya da `val_loss`, 2AFC'de ayrıca `val_acc`), rejim, seed ve eğitim ayarları (`cfg`) var. Kaydedilen ağırlık, doğrulama kaybının en düşük olduğu epoch'a ait.

## Yükleme

```python
from model.train import load_regression
from model.train_2afc import load_2afc

net, ck = load_regression("modeller/model_regresyon_B-fiz_seed0.pt")
net2, ck2 = load_2afc("modeller/epoch20/model_2afc_B-fiz_seed0.pt")
print(ck["epoch"], ck["cfg"])
```
