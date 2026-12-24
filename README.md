# Online Retail Müşteri Segmentasyonu

UCI Online Retail işlem verisinden müşteri bazlı RFM özellikleri çıkarılır ve hiyerarşik kümeleme ile alışveriş profilleri oluşturulur. Proje, yaygın Mall Customers örneği yerine gerçek işlem kayıtları içeren UCI Online Retail veri setini kullanır.

## Proje ve veri kaynağı

- **Amaç:** Müşterileri son alışveriş zamanı, fatura sıklığı ve toplam harcamalarına göre keşifsel segmentlere ayırmak.
- **Kaynak:** [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), Chen, D. (2015), DOI [10.24432/C5BW33](https://doi.org/10.24432/C5BW33).
- **Lisans:** UCI sayfasında CC BY 4.0 olarak belirtilmiştir. Uygun atıf verilerek paylaşım ve uyarlamaya izin verir.
- **Ham dosya:** `data/raw/online_retail_extract/Online Retail.xlsx` (yaklaşık 22.6 MB; 541,909 işlem satırı, 8 alan). Depoya dahil edilmiştir.
- **Alanlar:** InvoiceNo (C öneki iptal), StockCode, Description, Quantity, InvoiceDate, UnitPrice (£), CustomerID ve Country.

UCI arşivinden indirilen dosya çıkarıldıktan sonra yukarıdaki yola yerleştirilebilir. Veri indirme/çıkarma gerekirse UCI sayfasındaki `Online Retail.xlsx` dosyasını kullanın.

## Kurulum ve çalıştırma

Python 3.10+ önerilir. Proje kök klasöründe:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_analysis.py
```

Etkileşimli çalışma için VS Code veya Jupyter'da `notebooks/proje.ipynb` dosyasını açıp hücreleri sırayla çalıştırın. Notebook, proje kök dizininden çalışmayı ve `run_analysis.py` dosyasını içe aktarmayı bekler.

## Yöntem

1. InvoiceDate datetime'a çevrilir; CustomerID, InvoiceDate, InvoiceNo, Quantity veya UnitPrice alanları eksik kayıtlar çıkarılır.
2. İptal faturaları (InvoiceNo `C` ile başlayanlar), Quantity $\leq 0$, UnitPrice $\leq 0$ ve yinelenen satırlar pozitif satın alma harcaması tanımı gereği temizlenir. Dönüşüm öncesi/sonrası sayılar raporlanır.
3. Müşteri başına Recency (gün), Frequency (benzersiz fatura sayısı), Monetary (Quantity × UnitPrice toplamı, £) ve baskın Country türetilir. Analiz tarihi son faturanın ertesi günüdür.
4. RFM değişkenlerine `log1p` ve `RobustScaler`; en yaygın 7 ülkeye `OneHotEncoder`, diğer ülkelere `Other` uygulanır. İşlem `Pipeline` ve `ColumnTransformer` içinde tutulur.
5. SciPy Ward dendrogramı ve Ward/complete/average AgglomerativeClustering seçenekleri karşılaştırılır. Sabit tohumlu, en fazla 2,500 müşterilik örneklem model seçimi için kullanılır; en küçük kümeye en az %3 pay koşulu uygulanır. Nihai Ward, k=3 seçimi dendrogramla ve daha kullanışlı üç farklı değer/sıklık profili üretmesiyle desteklenmiştir; tüm müşteri kayıtlarına uygulanır.
6. Nihai değerlendirme: Silhouette (yüksek genellikle daha iyi), Davies–Bouldin (düşük genellikle daha iyi), Calinski–Harabasz (yüksek genellikle daha iyi), ayrıca özgün RFM birimleriyle profil yorumlama.

Kümeleme gözetimsiz olduğundan klasik train/test split, Accuracy, F1-score ve confusion matrix kullanılmaz. PCA yalnızca görselleştirme içindir; kümeleme PCA bileşenlerinde eğitilmez. Ülke özelliği modele dahildir, bu nedenle ülkeye bağlı ayrışma iş profili yorumu sırasında dikkate alınmalıdır.

## Çıktılar

`python run_analysis.py` çalıştırınca aşağıdakiler üretilir:

- `outputs/rfm_customers.csv`: müşteri düzeyinde RFM verisi.
- `outputs/rfm_customers_with_clusters.csv`: her müşterinin küme etiketi.
- `outputs/model_comparison.csv`: linkage ve k karşılaştırma metrikleri.
- `outputs/cluster_profiles.csv`: küme büyüklüğü ile özgün ölçekte ortalama/medyan RFM profilleri.
- `outputs/cluster_country_mix_pct.csv`: küme içindeki ülke dağılımları.
- `outputs/figures/`: EDA histogram/kutu grafikleri, korelasyon, ülke grafiği, dendrogram, metrik kıyası, kümeler ve PCA görselleri.

![RFM korelasyon ısı haritası](outputs/figures/02_rfm_korelasyon.png)

![Ward dendrogram](outputs/figures/05_ward_dendrogram.png)

![PCA küme görselleştirmesi](outputs/figures/08_kumeler_pca.png)

## Bulgular ve model seçimi

Doğrulanmış çalıştırma sonucu: **Ward linkage, k=3**. Nihai metrikler (Silhouette 2,000 müşterilik sabit örneklemde; diğer iki skor tüm 4,338 müşteri üzerinde): Silhouette **0.2989**, Davies–Bouldin **1.0582**, Calinski–Harabasz **2080.29**. Metrikler kesin kalite kanıtı değildir; seçimde dendrogram, en az %3 min. küme payı ve profil yorumlanabilirliği birlikte değerlendirilmiştir.

| Küme | Müşteri | Recency medyan (gün) | Frequency medyan (fatura) | Monetary medyan (£) | Temkinli profil |
|---:|---:|---:|---:|---:|---|
| 0 | 2,586 (%59.61) | 107 | 1 | 349.04 | Daha seyrek ve daha düşük harcama |
| 1 | 1,509 (%34.79) | 20 | 5 | 1,614.91 | Daha yakın zamanda alışveriş yapan, orta sıklıkta grup |
| 2 | 243 (%5.60) | 5 | 18 | 6,910.78 | Çok sık ve yüksek harcama yapan küçük grup |

Veride müşteri başına medyan fatura sayısı 2, üst çeyrek 5'tir; yoğun şekilde çarpık alışveriş dağılımı ve birkaç yüksek harcama uç değeri bulunur. Bu nedenle segment büyüklükleri, medyanlar ve ham CSV profilleri ortalamalarla birlikte yorumlanmalıdır. Birleşik Krallık, her üç kümede de müşterilerin yaklaşık %89–99'unu oluşturur; coğrafi kapsama sınırlıdır.

İş kullanımı örnekleri: yakın zamanda ve sık alışveriş yapan müşteriler için sadakat iletişimi; uzun süredir dönmeyen müşteriler için yeniden kazanım kampanyası; yüksek Monetary profilleri için müşteri değerine uygun hizmet. Bunlar deneyle doğrulanması gereken önerilerdir, modelin kanıtladığı nedensel sonuçlar değildir.

## Sınırlılıklar ve veri gizliliği

- İptal/negatif satış satırları kapsam dışıdır; iade davranışını modellemiyoruz.
- Geçmiş dönem RFM değerleri gelecekteki davranışı garanti etmez.
- Hiyerarşik yöntemlerin çalışma/memory maliyeti yaklaşık karesel ölçeklenir; dendrogram ve yöntem kıyası örneklemde yapılır.
- Ülke kategorisi clustering input'una dahil olduğundan bazı segmentler kısmen coğrafyayı yansıtabilir.
- Dataset'in kayıtları tarihsel ticari harekettir; ham dosya lisans şartlarına göre atıfla kullanılır. Projeye kişisel/gizli erişim bilgisi eklenmemiştir.
