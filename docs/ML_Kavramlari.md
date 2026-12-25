# Projedeki ML ve MLOps kavramları

Sayılar, yayındaki **v4** modeline ve 1000 müşterilik test setine aittir (25 Aralık 2026'da yeniden hesaplandı).

## 1. Problem ve veri

| Kavram | Açıklama | Projede |
|---|---|---|
| Churn | Müşterinin hizmeti bırakması. | Hedef sütun `Churn` (Yes/No) |
| Gözetimli öğrenme | Modelin, doğru cevabı bilinen örneklerden öğrenmesi. | 5043 etiketli müşteri |
| İkili sınıflandırma | İki sınıftan birini tahmin etme. | Ayrılır / ayrılmaz |
| Özellik (feature) | Modele verilen girdi sütunu. | 19 ham sütun var, v4 18'ini kullanıyor |
| Sınıf dengesizliği | Bir sınıfın diğerinden çok daha az olması. | Müşterilerin %26,5'i ayrılıyor |
| Train / test ayrımı | Modelin eğitimde görmediği veriyle ölçülmesi. | `test_holdout`: 1000 satır |
| Stratified split | Bölerken sınıf oranını her parçada koruma. | Tüm batch'lerde yaklaşık %26,5 |
| Seed | Rastgeleliği sabitleyip sonucu tekrarlanabilir yapan sayı. | 42 |

## 2. Ön işleme (`src/features/preprocess.py`)

| Kavram | Açıklama | Projede |
|---|---|---|
| Eksik değer doldurma (imputation) | Boş hücrelere mantıklı bir değer yazma. | Boş `TotalCharges` = `tenure × MonthlyCharges` |
| Standardizasyon | Sayısal sütunu ortalaması 0, standart sapması 1 olacak şekilde ölçekleme. Dağılımın şeklini değiştirmez, yani veriyi "normal dağılıma" çevirmez. | `StandardScaler` |
| One-hot encoding | Her kategori için ayrı bir 0/1 sütunu açma. | 18 özellik → 44 sütun |
| Pipeline | Ön işleme ve modeli tek nesnede birleştirme. Eğitimde ve tahminde aynı adımların çalışmasını sağlar. | `Pipeline(preprocess, model)` |
| Veri sızıntısı (leakage) | Test bilgisinin eğitime karışması; sonuçları olduğundan iyi gösterir. | Pipeline yalnızca eğitim verisiyle `fit` edildiği için ortalama gibi değerler testten öğrenilmez |

## 3. Modeller (`src/models/train.py`)

**Lojistik regresyon (yayındaki model).** Özellikleri katsayılarla çarpıp toplar, sonucu sigmoid fonksiyonuyla 0–1 arasına çevirir. Artı katsayı riski artırır, eksi katsayı azaltır. v4'ten örnekler:

- Abonelik süresi: −1,27 (uzun süredir müşteri olan daha az ayrılıyor)
- İki yıllık sözleşme: −0,72
- Aydan aya sözleşme: +0,67
- Fiber internet: +0,32

**Random forest (denendi, yayında değil).** Verinin ve özelliklerin rastgele parçalarıyla çok sayıda karar ağacı kurup sonuçlarını birleştirir. batch_1'de AUC 0,8474 verdi; lojistik regresyon 0,8472 verdi. Fark yok denecek kadar az olduğu için daha kolay açıklanan model makul seçim.

| Kavram | Açıklama | Projede |
|---|---|---|
| Hiperparametre | Eğitimden önce elle seçilen ayar. | `configs/params.yaml` |
| Regularization (`C`) | Katsayıların aşırı büyümesini cezalandırma. `C` küçüldükçe ceza artar. | `C = 1.0` |
| `class_weight="balanced"` | Az görülen sınıfın hatalarına daha çok ağırlık verme. | Recall'u 0,56'dan 0,81'e çıkarıyor |
| Overfitting | Modelin eğitim verisini ezberleyip yeni veride kötüleşmesi. | Belirtisi yok: eğitim AUC 0,847, test AUC 0,849 |
| Cross-validation | Veriyi k parçaya bölüp her seferinde birini test olarak kullanma. Sonucun şansa bağlılığını gösterir. | 5 katlı: 0,843 ± 0,006 |

## 4. Metrikler

Eşik 0,5 iken v4'ün karışıklık matrisi (confusion matrix):

| | "Ayrılır" dedi | "Ayrılmaz" dedi |
|---|---|---|
| **Gerçekten ayrıldı** (265) | 215 doğru (TP) | 50 kaçırdı (FN) |
| **Gerçekte ayrılmadı** (735) | 217 yanlış alarm (FP) | 518 doğru (TN) |

| Metrik | Cevapladığı soru | v4 |
|---|---|---|
| Accuracy | Tüm tahminlerin kaçı doğru? | 0,733 |
| Precision | "Ayrılır" dediklerimin kaçı gerçekten ayrıldı? 215 / 432 | 0,498 |
| Recall | Ayrılanların kaçını yakaladım? 215 / 265 | 0,811 |
| F1 | Precision ve recall'un harmonik ortalaması | 0,617 |
| ROC-AUC | Rastgele seçilen bir ayrılana, rastgele seçilen bir kalandan daha yüksek risk verme olasılığı. 0,5 yazı tura, 1 kusursuz. | 0,849 |

**Accuracy burada yanıltıcı.** Herkese "ayrılmaz" diyen bir model 0,735 alır, yani v4'ten yüksek; ama tek bir ayrılanı bile bulamaz. Bu yüzden recall ve ROC-AUC'ye bakılıyor.

**Karar eşiği (threshold).** Olasılığı evet/hayır'a çeviren sınır. Eşik yükseldikçe yanlış alarm azalır, kaçırılan müşteri artar:

| Eşik | Precision | Recall | F1 |
|---|---|---|---|
| 0,3 | 0,427 | 0,925 | 0,584 |
| 0,5 (şu anki) | 0,498 | 0,811 | 0,617 |
| 0,7 | 0,625 | 0,623 | 0,624 |

Doğru eşik, kaçırılan müşterinin maliyetiyle gereksiz kampanyanın maliyetine göre seçilir. Seçim test setinde değil, ayrı bir doğrulama setinde yapılmalıdır.

**Kalibrasyon.** "%70 risk" denen müşterilerin gerçekten yaklaşık %70'inin ayrılması. v4 kalibre değil: ortalama tahmini %41,9, gerçek oran %26,5. 0,6–0,8 arası risk verilen 200 müşterinin yalnızca %44'ü ayrılmış. Sebebi `class_weight="balanced"`. Sıralama güvenilir, ama arayüzdeki yüzde gerçek olasılık olarak okunmamalı.

## 5. Modeli açıklama (`src/models/importance.py`)

| Kavram | Açıklama | Projede |
|---|---|---|
| Permutation importance | Bir özelliğin değerlerini karıştırıp AUC'nin ne kadar düştüğüne bakma. | Abonelik süresi %65,9; sözleşme %14,1 |
| Ablasyon | Özellikleri çıkarıp modeli yeniden eğiterek kaybı ölçme. | 18 yerine ilk 4 özellikle AUC 0,839 |
| Çoklu doğrusallık (multicollinearity) | Özelliklerin birbirinden hesaplanabilmesi; katsayıların yorumunu bozar. | Aylık ücret hizmetlerden belli olduğu için (R² = 0,9988) katsayısı ters çıktı ve modelden çıkarıldı |
| Training-serving skew | Eğitimdeki verinin canlıdakinden farklı hesaplanması. | Arayüz ve eğitim toplam ücret için aynı formülü kullanıyor |

## 6. MLOps

| Kavram | Açıklama | Projede |
|---|---|---|
| Veri versiyonlama | Verinin hangi halinin kullanıldığını izleme. Git küçük `.dvc` dosyasını, DVC asıl veriyi tutar. | `data-v1`, `data-v2` etiketleri |
| Experiment tracking | Her eğitimin parametre, metrik ve çıktısını kaydetme. | MLflow run'ları |
| Model Registry | Modellerin numaralı sürümlerle tutulduğu depo. | `telco-churn` v1–v4 |
| Alias | Bir sürümü gösteren, taşınabilir etiket. API sürüm numarasını değil alias'ı okur. | `champion` → v4 |
| Champion / challenger | Yayındaki model ve onun yerine geçmeye aday model. | Şu an ikisi de v4, yani bekleyen aday yok |
| Rollback | Sorun çıkınca eski sürüme dönme. | `set_alias --version 2` |
| Model serving | Modeli bir API üzerinden kullanıma açma. | FastAPI `/predict` |
| Data drift | Girdi dağılımının zamanla değişmesi. | batch_3'te kayma yok (0/19 sütun) |
| Concept drift | Girdi ile sonuç arasındaki ilişkinin değişmesi. Etiket gelmeden anlaşılamaz. | batch_3'te v4 AUC 0,852; bozulma yok |
| Wasserstein / Jensen-Shannon | İki dağılımın farkını ölçen mesafeler; ilki sayısal, ikincisi kategorik sütunlarda. | Evidently, sütun eşiği 0,1 |
| CI | Her push ve PR'da testlerin otomatik çalışması. | GitHub Actions: ruff, pytest, Docker build |

## Model sürümleri (Docker'daki MLflow)

| Sürüm | Fark | AUC | Recall |
|---|---|---|---|
| v1 | batch_1 | 0,8472 | 0,800 |
| v2 | batch_1 + batch_2 | 0,8481 | 0,811 |
| v3 | v2 ile aynı ayar ve metrikler | 0,8481 | 0,811 |
| **v4** | v2 verisi, aylık ücret modelde yok | 0,8489 | 0,811 |

AUC farkları (en çok 0,002) cross-validation oynamasından (± 0,006) küçük. v4'ün tercih sebebi daha yüksek doğruluk değil, aylık ücret değişince mantıklı tepki vermesi.

Sürüm değiştirme:

```bash
python -m src.models.set_alias --list         # sürümleri göster
python -m src.models.set_alias --version 2    # v2'ye geç, API'yi yenile
```
