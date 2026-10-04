# Data Science - Öğrenci Öğrenme Analitiği Projeleri

Bahçeşehir Üniversitesi data science dersi kapsamında Python ile yürüttüğüm üç çalışma. Üçü de aynı soruyu farklı derinliklerde ele alıyor: öğrenci başarısını hangi davranışlar açıklıyor ve riskli öğrenciler verilerden önceden tespit edilebilir mi.

Projeler veri temizliğinden özellik üretimine, boyut indirgemeden sınıflandırma ve kümelemeye kadar bütün adımları içeriyor.

**Kullanılan araçlar:** Python, NumPy, pandas, scikit-learn, Matplotlib, Seaborn, Jupyter

## Projeler


| #   | Proje                                                                           | Konu                                            | Yöntemler                                          |
| --- | ------------------------------------------------------------------------------- | ----------------------------------------------- | -------------------------------------------------- |
| 01  | [NumPy ve pandas ile öğrenci performans analizi](StudentPerformanceAnalyzer.py) | 350 öğrencilik veri setinde temizlik ve keşif   | Vektörel işlemler, grup bazlı doldurma, korelasyon |
| 02  | [Öğrenme analitiği boru hattı](learning-analytics-pipeline.ipynb)               | Kirli veriden sınıflandırmaya sekiz adımlı akış | PCA, lojistik regresyon, K-Means                   |
| 03  | [Akıllı kampüs öğrenme analitiği](smart-campus-learning-analytics.ipynb)        | Üç kaynağın birleştirilmesi ve risk tahmini     | Zaman serisi, karar ağacı, kümeleme                |


---



## 01. NumPy ve pandas ile Öğrenci Performans Analizi

**Dosya:** `[StudentPerformanceAnalyzer.py](StudentPerformanceAnalyzer.py)`
**Veri:** `[data/student_performance.csv](data/student_performance.csv)`, 350 öğrenci ve 17 değişken

Matematik, okuma ve yazma puanlarının bulunduğu bir veri setinde önce NumPy ile vektörel işlemler, ardından pandas ile temizlik ve keşif yapılıyor.

### NumPy bölümü

Puan sütunları diziye çevrilip eksik değerleri yok sayan istatistiklerle özetleniyor. Ağırlıklı bir bileşik puan üretiliyor (matematik 0.40, okuma 0.30, yazma 0.30) ve öğrenciler Fail, Pass, Merit, Distinction kategorilerine ayrılıyor. Z skoru standardizasyonu, karekök dönüşümü ve sütun yığma ile satır ve sütun bazlı karşılaştırmalar yapılıyor.

### pandas bölümü

- `loc`, `iloc`, boolean maskeleme ve `isin` ile filtreleme
- Devamsızlığı 15 günün üzerinde olan öğrencilerin matematik puanı bilinçli olarak eksik hale getirilip gerçekçi bir eksik veri senaryosu kuruluyor
- Puan dağılımları çarpık olduğu için ortalama yerine medyan tercih ediliyor, üstelik **her okulun kendi medyanı** kullanılarak grup bazlı doldurma yapılıyor
- Sağlık gibi kategorik değişkenlerde mod kullanılıyor
- `pd.cut` ile not kategorileri, çarpıklık ve basıklık ölçümleri, cinsiyet, okul ve hazırlık kursu kırılımında ortalamalar, korelasyon matrisi



### Bulgular

Dosyanın sonunda yazılı olarak raporlanan sonuçlar:

- Hazırlık kursunu tamamlayan öğrencilerin final ortalaması tamamlamayanlardan yaklaşık **yüzde 16.8 daha yüksek**
- Final notuyla en güçlü ilişkiye sahip değişken **devamsızlık**, ilişki negatif yönlü
- Matematik puanı en yüksek standart sapmaya sahip, yani öğrenciler arasındaki en büyük farklılık matematikte

---



## 02. Öğrenme Analitiği Boru Hattı

**Dosya:** `[learning-analytics-pipeline.ipynb](learning-analytics-pipeline.ipynb)`
**Veri:** Notebook içinde, sabit seed ile üretiliyor (90 öğrenci)

Veri bilinçli olarak kirli üretiliyor. Departman isimleri yedi farklı biçimde yazılmış, çalışma saatleri negatif olabiliyor, uyku saatleri mantık dışı değerler alabiliyor ve kimlik numaraları tekrar edebiliyor. Sekiz adımda bu veri karar verilebilir hale getiriliyor.

### Temizlik ve özellik üretimi

Kategorik yazım farklılıkları küçük harfe çevirme ve boşluk temizleme ile tekleştiriliyor, tekrar eden kayıtlar siliniyor. Mantık dışı değerler önce eksik hale getirilip sonra medyanla dolduruluyor, çünkü medyan aykırı değerlerden etkilenmiyor.

Ardından dört yeni değişken üretiliyor:

- **Overall_Score:** quiz, proje ve katılım ağırlıklı birleşik başarı puanı
- **Performance_Level:** `np.select` ile üç seviyeli etiketleme (85 ve üzeri, 70 ile 85 arası, 70 altı)
- **Engagement_Band:** `pd.cut` ile platform tıklama sayısının eşit genişlikte üç aralığa bölünmesi
- **Teaching_Method kuklaları:** `get_dummies` ile kategorik değişkenin sayısallaştırılması

Danışman e posta adresleri düzenli ifadeyle doğrulanıyor (`^student(\d+)@bahcesehir\.edu\.tr$`) ve biçime uymayanlar raporlanıyor.

### PCA

Sekiz sayısal değişken standartlaştırılıp temel bileşen analizine sokuluyor.


| Bileşen | Açıklanan varyans | En güçlü katkılar                                                             |
| ------- | ----------------- | ----------------------------------------------------------------------------- |
| PC1     | %17.22            | Devam oranı (-0.553), video dakikası (-0.540), quiz puanı (+0.416)            |
| PC2     | %16.31            | Platform tıklaması (-0.579), çalışma saati (+0.577), forum gönderisi (+0.477) |


İlk iki bileşen toplam varyansın yalnızca **yüzde 33.53** ünü açıklıyor. Bu, değişkenlerin birbirinden büyük ölçüde bağımsız olduğunu gösteriyor, yani başarıyı tek bir gizli faktöre indirgemek mümkün değil.

### Sınıflandırma ve değerlendirmenin sınırı

Lojistik regresyon modeli 70/30 ayrımıyla eğitiliyor ve eğitim setinde **0.905** doğruluk veriyor. Katsayılara bakıldığında devam oranı (1.048) açık ara en etkili değişken, onu proje puanı (0.333) ve quiz puanı (0.226) izliyor.

Asıl öğretici kısım test setinde ortaya çıkıyor. Test kümesindeki on öğrencinin tamamı At_Risk sınıfında olduğu için karışıklık matrisinden hesaplanan metrikler şöyle:


| Ölçüt     | Değer |
| --------- | ----- |
| Accuracy  | %100  |
| Precision | %0    |
| Recall    | %0    |
| F1        | %0    |


Doğruluk mükemmel görünürken model tek bir pozitif örnek bile yakalayamıyor. Bu, dengesiz veride doğruluk ölçütüne tek başına güvenilemeyeceğinin somut bir örneği ve çalışmada ayrıca yorumlanıyor.

### Kümeleme

K değeri 2 ile 6 arasında denenip WCSS ve siluet skoru karşılaştırılıyor. En iyi siluet skoru **K=4** te elde ediliyor (0.127). Dört küme sırasıyla 26, 24, 24 ve 16 öğrenci içeriyor ve küme merkezleri PCA düzleminde görselleştiriliyor.

---



## 03. Akıllı Kampüs Öğrenme Analitiği

**Dosya:** `[smart-campus-learning-analytics.ipynb](smart-campus-learning-analytics.ipynb)`
**Veri:** Notebook içinde üretiliyor, 240 öğrenci ve 12 haftalık aktivite kaydı

Bu çalışma tek tablo yerine **üç ayrı kaynakla** başlıyor: öğrenci bilgileri, haftalık platform aktivitesi ve değerlendirme sonuçları. On bölümde bu kaynaklar birleştirilip risk tahminine kadar götürülüyor.

### Veri kalitesi

Ham veride cinsiyet altı farklı biçimde yazılmış (Female, Male, F, M, female, male), departman isimleri kısaltmalarla karışmış, bazı satırlarda hiç değer yok. Buna ek olarak mantık dışı kayıtlar var: 24 saati aşan çalışma süreleri ve negatif platform girişleri. Kategorik eksikler Unknown kategorisine alınıyor, sayısal eksikler medyanla dolduruluyor, mantık dışı değerler düzeltiliyor ve temizlenmiş tablolar ayrı dosyalara yazılıyor.

### Birleştirme ve türetme

Haftalık aktivite öğrenci bazında özetleniyor, üç kaynak `student_id` üzerinden birleştiriliyor. Ardından türetilmiş değişkenler üretiliyor (devam oranı 0.75 üzeri, yüksek platform kullanımı) ve departman ile sınıf kırılımında pivot tablo çıkarılıyor.

### Keşif ve zaman serisi

Altı farklı görselleştirme üretiliyor: final puanı histogramı, departman bazında kutu grafiği, çalışma saati ve final puanı saçılımı, departman bazında risk oranı, haftalık platform girişi çizgisi ve departman ile kulüp katılımı kırılımında gruplu çubuk grafik.

Zaman serisi bölümünde haftalık tarihler datetime tipine çevrilip indeks olarak kullanılıyor, haftalık eğilimler çıkarılıyor ve **üç haftalık hareketli ortalama** ile dalgalanma yumuşatılıyor.

### Korelasyon ve bulgular

Korelasyon matrisinde en dikkat çekici ilişki çalışma saati ile platform girişi arasında (**0.89**). Bu iki değişken aynı davranışı ölçüyor, dolayısıyla modele birlikte girmeleri çoklu doğrusal bağlantı riski taşıyor.

Departman kırılımında risk oranları:


| Departman              | Final ortalaması | Risk oranı |
| ---------------------- | ---------------- | ---------- |
| Industrial Engineering | 81.01            | %5         |
| Computer Engineering   | 79.67            | %4         |
| AI Engineering         | 79.54            | %5         |
| Software Engineering   | 78.55            | %8         |




### Sınıflandırma

Karar ağacı modeli (derinlik 5) tabakalı 80/20 ayrımıyla eğitiliyor.


| Ölçüt     | Değer |
| --------- | ----- |
| Accuracy  | 0.938 |
| Precision | 0.333 |
| Recall    | 0.500 |
| F1        | 0.400 |


Karışıklık matrisi 44 doğru negatif, 2 yanlış pozitif, 1 yanlış negatif ve 1 doğru pozitif veriyor. Defterde bu sonucun sınırları açıkça tartışılıyor: 240 öğrencinin yalnızca 12 si risk altında, yani ciddi bir sınıf dengesizliği var ve örneklem küçük.

### Kümeleme

K-Means ile k=2 ve k=3 denenip kümeler yorumlanabilir isimlerle etiketleniyor.


| Küme                              | Ortalama çalışma saati | Platform girişi | Değerlendirme ortalaması |
| --------------------------------- | ---------------------- | --------------- | ------------------------ |
| High Engagement, High Performance | 8.18                   | 20.02           | 70.31                    |
| Campus Active, Medium Performance | 5.56                   | 13.37           | 68.52                    |
| Low Engagement, Low Performance   | 5.02                   | 12.15           | daha düşük               |


---



## Depo Yapısı

```
.
├── README.md
├── StudentPerformanceAnalyzer.py
├── data/
│   └── student_performance.csv
├── learning-analytics-pipeline.ipynb
└── smart-campus-learning-analytics.ipynb
```

## Öne Çıkan Noktalar

- Üç çalışmanın tamamında eksik veri stratejisi gerekçelendiriliyor, medyan ile ortalama arasındaki tercih çarpıklık ölçülerek yapılıyor
- Tek bir global ortalama yerine grup bazlı doldurma kullanılıyor
- Model başarısı yalnızca doğrulukla değil, karışıklık matrisinden elle hesaplanan metriklerle değerlendiriliyor
- Dengesiz sınıf ve küçük örneklem gibi sınırlar gizlenmiyor, açıkça yazılıyor
- Kümeler sayı olarak bırakılmıyor, yorumlanabilir isimlerle etiketleniyor



## English Summary

Three Python studies on student learning analytics, carried out for data science courses. The first works through a 350 student dataset with NumPy vectorized operations and pandas, using school level median imputation and reporting that exam preparation raises final grades by about 16.8 percent while absences show the strongest negative correlation with performance. The second builds an eight step pipeline on a deliberately dirty synthetic dataset, covering regex validation, PCA where the first two components explain only 33.53 percent of variance, logistic regression reaching 0.905 training accuracy, and a confusion matrix that shows 100 percent accuracy alongside zero recall, a concrete demonstration of why accuracy alone is misleading under class imbalance. The third joins three separate sources for 240 students across 12 weeks, adds time series indexing and rolling averages, and trains a decision tree reaching 0.938 accuracy with 0.5 recall, with the class imbalance and sample size limits documented explicitly.