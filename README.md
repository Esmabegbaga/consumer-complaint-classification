# Consumer Complaint Classification

## 📌 Proje Hakkında

Bu proje, ABD **Consumer Financial Protection Bureau (CFPB)** tarafından yayımlanan gerçek tüketici şikâyetlerini kullanarak, serbest metin biçimindeki şikâyetlerin ilgili finansal ürün ve hizmet kategorilerine otomatik olarak sınıflandırılmasını amaçlayan bir **Doğal Dil İşleme (NLP) ve Makine Öğrenmesi** çalışmasıdır.

Proje kapsamında milyonlarca tüketici şikâyeti analiz edilmiş, veri temizleme ve metin ön işleme süreçleri uygulanmış, metinler **TF-IDF** yöntemiyle sayısal özelliklere dönüştürülmüş ve üç farklı makine öğrenmesi algoritmasının performansı karşılaştırılmıştır.

En başarılı model, **Linear Support Vector Machine (Linear SVM)** olarak belirlenmiş ve eğitilen model bir **Streamlit uygulamasına** entegre edilerek yeni şikâyetlerin gerçek zamanlı olarak sınıflandırılabildiği bir arayüz geliştirilmiştir.

---

## 🎯 Projenin Amacı

Finans kuruluşlarına ulaşan yüksek hacimli müşteri şikâyetlerinin manuel olarak incelenmesi zaman ve insan kaynağı gerektirmektedir.

Bu projenin temel amacı, bir tüketicinin yazdığı şikâyet metninden hareketle şikâyetin hangi finansal ürün veya hizmet kategorisiyle ilişkili olduğunu otomatik olarak belirleyen bir sınıflandırma sistemi geliştirmektir.

Örneğin sistem;

- kredi raporlama problemlerini,
- borç tahsilatı şikâyetlerini,
- banka hesabı problemlerini,
- mortgage şikâyetlerini,
- öğrenci kredisi problemlerini

şikâyet metninin içeriğine göre otomatik olarak ilgili kategoriye yönlendirebilmektedir.

---

## 📊 Veri Seti

Projede **Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database** kullanılmıştır.

Ham veri seti:

- **17.324.137** şikâyet kaydı
- **16** orijinal değişken
- Yaklaşık **8.6 GB** CSV verisi
- **3.842.938** adet tüketici şikâyet metni içeren kayıt

Ham veri setinin tamamının belleğe yüklenmesi yerine büyük veri boyutu nedeniyle veriler **chunk-based processing** yaklaşımıyla parçalar hâlinde okunarak analiz edilmiştir.

### Kullanılan temel alanlar

- `Complaint ID`
- `Product`
- `Consumer complaint narrative`

Modelin hedef değişkeni finansal ürün/hizmet kategorisi, bağımsız değişkeni ise tüketicinin yazdığı şikâyet metnidir.

---

## 🔎 Veri Keşfi ve EDA

Keşifsel veri analizi aşamasında:

- toplam kayıt sayısı,
- şikâyet metni bulunan/bulunmayan kayıtlar,
- ürün kategorilerinin dağılımı,
- kategori dengesizliği,
- metin uzunlukları,
- tarihsel ürün kategorileri

incelenmiştir.

Şikâyet metni bulunan kayıtların dağılımı incelendiğinde veri setinin belirgin biçimde **dengesiz (imbalanced)** olduğu görülmüştür.

Özellikle `Credit Reporting` kategorisinin veri setinin önemli bir bölümünü oluşturması, model değerlendirme stratejisinde yalnızca Accuracy kullanılmamasının temel nedenlerinden biridir.

---

## 🧹 Veri Ön İşleme

Ham veri doğrudan model eğitiminde kullanılmamıştır.

Ön işleme sürecinde aşağıdaki işlemler gerçekleştirilmiştir:

1. Şikâyet metni bulunmayan kayıtlar çıkarıldı.
2. Tarihsel CFPB ürün kategorileri standartlaştırıldı.
3. Aynı şikâyet metninin farklı hedef kategorilerle eşleştiği çelişkili kayıtlar tespit edildi.
4. Çelişkili şikâyet metinleri veri setinden çıkarıldı.
5. Tekrarlanan şikâyet metinleri kaldırıldı.
6. İstatistiksel olarak aşırı az örneğe sahip kategoriler çıkarıldı.
7. Metinler küçük harfe dönüştürüldü.
8. URL ve HTML yapıları temizlendi.
9. Sayısal ve gereksiz özel karakterler kaldırıldı.
10. Fazla boşluklar normalize edildi.
11. Temizleme sonrasında anlamlı içerik barındırmayan çok kısa metinler filtrelendi.

Ön işleme sonunda:

**2.581.624 temiz ve benzersiz şikâyet kaydı** elde edildi.

Nihai problem **13 sınıflı bir metin sınıflandırma problemi** olarak ele alındı.

---

## 🏷️ Nihai Sınıflar

Model aşağıdaki 13 finansal ürün/hizmet kategorisini tahmin etmektedir:

- Credit Reporting
- Debt Collection
- Checking/Savings Account
- Mortgage
- Credit Card
- Credit Card/Prepaid Card
- Money Transfer
- Student Loan
- Vehicle Loan/Lease
- Payday/Personal Loan
- Prepaid Card
- Consumer Loan
- Debt/Credit Management

---

## 🧠 Metinlerin Sayısallaştırılması

Makine öğrenmesi algoritmalarının metinleri doğrudan işleyememesi nedeniyle şikâyet metinleri **TF-IDF (Term Frequency–Inverse Document Frequency)** yöntemiyle sayısal özelliklere dönüştürülmüştür.

Kullanılan temel TF-IDF parametreleri:

```python
TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.95,
    sublinear_tf=True
)
```

Bu yapı sayesinde hem tek kelimeler (**unigram**) hem de iki kelimelik ifadeler (**bigram**) modele özellik olarak sunulmuştur.

Özellik uzayı maksimum **50.000 özellik** ile sınırlandırılmıştır.

Veri sızıntısını (**data leakage**) önlemek amacıyla TF-IDF yalnızca eğitim verisi üzerinde öğrenilmiş (`fit`), test verisine ise yalnızca dönüşüm (`transform`) uygulanmıştır.

---

## 🧪 Modelleme Stratejisi

Temizlenmiş 2.581.624 kayıt içerisinden sınıf dağılımı korunarak **500.000 kayıtlık stratified örneklem** oluşturulmuştur.

Modelleme verisi:

| Veri | Gözlem Sayısı |
|---|---:|
| Temiz veri | 2.581.624 |
| Modelleme örneklemi | 500.000 |
| Eğitim verisi | 400.000 |
| Test verisi | 100.000 |

Train/Test ayrımı **%80 eğitim – %20 test** olacak şekilde ve sınıf oranları korunarak gerçekleştirilmiştir.

---

## 🤖 Kullanılan Modeller

Projede üç farklı klasik makine öğrenmesi algoritması karşılaştırılmıştır.

### Logistic Regression

Yüksek boyutlu ve seyrek TF-IDF matrisleriyle çalışabilen güçlü bir doğrusal sınıflandırma algoritması olması nedeniyle temel modellerden biri olarak kullanılmıştır.

### Linear SVM

Linear SVM, özellikle yüksek boyutlu metin sınıflandırma problemlerinde güçlü performans göstermesi nedeniyle projeye dahil edilmiştir.

TF-IDF tarafından oluşturulan 50.000 boyutlu seyrek özellik uzayında sınıflar arasında etkili karar sınırları oluşturabilmektedir.

### Multinomial Naive Bayes

Multinomial Naive Bayes, metin sınıflandırma problemlerinde yaygın kullanılan hızlı ve düşük hesaplama maliyetli olasılıksal bir algoritmadır.

Projede güçlü doğrusal modellerle hız/performans karşılaştırması yapabilmek amacıyla kullanılmıştır.

---

## 📈 Model Sonuçları

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Eğitim Süresi |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7961 | 0.5584 | **0.6778** | 0.6037 | 0.8071 | 401.04 sn |
| **Linear SVM** | **0.8181** | **0.5942** | 0.6266 | **0.6077** | **0.8214** | 350.51 sn |
| Multinomial Naive Bayes | 0.7621 | 0.5188 | 0.4752 | 0.4620 | 0.7578 | **1.17 sn** |

---

## 🏆 Model Seçimi

Nihai model olarak **Linear SVM** seçilmiştir.

Linear SVM:

- **%81,81 Accuracy**
- **0,6077 Macro F1**
- **0,8214 Weighted F1**

değerlerine ulaşarak genel performans açısından en dengeli sonucu üretmiştir.

Veri setindeki ciddi sınıf dengesizliği nedeniyle model seçiminde yalnızca Accuracy metriğine dayanılmamıştır.

Özellikle her sınıfa eşit önem veren **Macro F1**, temel değerlendirme ölçütlerinden biri olarak kullanılmıştır.

Logistic Regression daha yüksek Macro Recall üretmesine rağmen Linear SVM; Accuracy, Macro Precision, Macro F1 ve Weighted F1 açısından daha başarılı sonuç vermiştir.

---

## 🔍 Hata Analizi

Linear SVM için oluşturulan **Confusion Matrix** ve sınıf bazlı Classification Report incelendiğinde modelin özellikle:

- Credit Reporting
- Mortgage
- Student Loan
- Checking/Savings Account

kategorilerinde güçlü performans gösterdiği görülmüştür.

Buna karşılık `Credit Card` ile `Credit Card/Prepaid Card` kategorileri arasında belirgin bir sınıflandırma örtüşmesi bulunmaktadır.

Bu durum, iki kategoride kullanılan finansal terminolojinin ve tüketici şikâyeti içeriklerinin birbirine oldukça benzer olmasıyla ilişkilendirilebilir.

`Consumer Loan` ve `Debt/Credit Management` gibi daha az örneğe sahip sınıflarda ise performansın düştüğü gözlemlenmiştir.

Bu sonuçlar, sınıf dengesizliğinin özellikle azınlık kategorilerinin öğrenilmesi üzerindeki etkisini göstermektedir.

---

## 🖥️ Streamlit Uygulaması

Eğitilen Linear SVM modeli bir **Streamlit web uygulamasına** entegre edilmiştir.

Uygulama üzerinden:

- proje özeti görüntülenebilir,
- EDA sonuçları incelenebilir,
- veri ön işleme süreci görüntülenebilir,
- üç modelin performansı karşılaştırılabilir,
- Linear SVM Confusion Matrix incelenebilir,
- sınıf bazlı Classification Report görüntülenebilir,
- yeni bir tüketici şikâyeti girilerek kategori tahmini yapılabilir.

Kullanıcı tarafından girilen yeni metin, eğitim sırasında kullanılan aynı temizleme fonksiyonundan geçirilmekte ve kayıtlı TF-IDF nesnesi kullanılarak özellik vektörüne dönüştürülmektedir.

Son aşamada kayıtlı Linear SVM modeli ilgili finansal ürün kategorisini tahmin etmektedir.

---

## 📁 Proje Yapısı

```text
proje/
│
├── app.py
├── README.md
├── clean_complaints.parquet
├── model_results.csv
│
├── models/
│   ├── linear_svm.pkl
│   └── tfidf.pkl
│
├── results/
│   ├── svm_confusion_matrix.png
│   └── svm_classification_report.csv
│
└── notebooks/
    ├── 01_EDA.ipynb
    ├── 02_Preprocessing.ipynb
    └── 03_Modeling.ipynb
```

> Büyük ham CFPB veri dosyasının boyutu nedeniyle `complaints.csv` GitHub deposuna dahil edilmemelidir.

---

## 🛠️ Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Linear SVM
- Multinomial Naive Bayes
- Matplotlib
- Joblib
- Streamlit
- Jupyter Notebook

---

## ▶️ Uygulamayı Çalıştırma

Projeyi klonladıktan sonra gerekli bağımlılıklar kurulmalıdır:

```bash
pip install -r requirements.txt
```

Ardından Streamlit uygulaması:

```bash
streamlit run app.py
```

komutuyla çalıştırılabilir.

---

## ⚠️ Projenin Sınırlılıkları

Çalışmanın sonuçları değerlendirilirken bazı sınırlılıkların dikkate alınması gerekmektedir.

CFPB veri setindeki finansal ürün kategorilerinin yıllar içerisinde değişmesi nedeniyle tarihsel kategoriler standartlaştırılmıştır. Bu işlem farklı dönemlerde kullanılan bazı kategoriler arasında semantik örtüşme oluşturabilir.

Ayrıca veri setinde ciddi sınıf dengesizliği bulunmaktadır. Bu nedenle yüksek örnek sayısına sahip kategoriler genel olarak daha başarılı öğrenilirken az temsil edilen sınıflarda performans düşmektedir.

Hesaplama maliyetini yönetebilmek amacıyla model eğitimi, temizlenmiş 2,58 milyon kaydın tamamı yerine sınıf dağılımını koruyan 500.000 kayıtlık bir örneklem üzerinde gerçekleştirilmiştir.

---

## 🚀 Gelecek Çalışmalar

Projenin ilerleyen sürümlerinde:

- gelişmiş sınıf dengeleme yöntemleri,
- model hiperparametre optimizasyonu,
- karakter tabanlı TF-IDF özellikleri,
- transformer tabanlı NLP modelleri,
- BERT tabanlı metin sınıflandırma,
- model açıklanabilirliği (XAI),
- güven skoru ve Top-N kategori önerileri

gibi yöntemlerle sistem geliştirilebilir.

---

## 📌 Sonuç

Bu çalışmada milyonlarca gerçek tüketici şikâyetinden oluşan büyük ölçekli bir veri seti üzerinde uçtan uca bir NLP sınıflandırma süreci gerçekleştirilmiştir.

Ham verinin işlenmesinden veri temizliğine, TF-IDF özellik çıkarımından makine öğrenmesi modellerinin karşılaştırılmasına ve modelin Streamlit üzerinden kullanılabilir hâle getirilmesine kadar tüm aşamalar tek bir proje içerisinde uygulanmıştır.

Elde edilen sonuçlarda **Linear SVM**, %81,81 doğruluk ve 0,6077 Macro F1 değeriyle karşılaştırılan modeller arasında en başarılı genel performansı göstermiş ve nihai sınıflandırma modeli olarak seçilmiştir.# Consumer Complaint Classification

## 📌 Proje Hakkında

Bu proje, ABD **Consumer Financial Protection Bureau (CFPB)** tarafından yayımlanan gerçek tüketici şikâyetlerini kullanarak, serbest metin biçimindeki şikâyetlerin ilgili finansal ürün ve hizmet kategorilerine otomatik olarak sınıflandırılmasını amaçlayan bir **Doğal Dil İşleme (NLP) ve Makine Öğrenmesi** çalışmasıdır.

Proje kapsamında milyonlarca tüketici şikâyeti analiz edilmiş, veri temizleme ve metin ön işleme süreçleri uygulanmış, metinler **TF-IDF** yöntemiyle sayısal özelliklere dönüştürülmüş ve üç farklı makine öğrenmesi algoritmasının performansı karşılaştırılmıştır.

En başarılı model, **Linear Support Vector Machine (Linear SVM)** olarak belirlenmiş ve eğitilen model bir **Streamlit uygulamasına** entegre edilerek yeni şikâyetlerin gerçek zamanlı olarak sınıflandırılabildiği bir arayüz geliştirilmiştir.

---

## 🎯 Projenin Amacı

Finans kuruluşlarına ulaşan yüksek hacimli müşteri şikâyetlerinin manuel olarak incelenmesi zaman ve insan kaynağı gerektirmektedir.

Bu projenin temel amacı, bir tüketicinin yazdığı şikâyet metninden hareketle şikâyetin hangi finansal ürün veya hizmet kategorisiyle ilişkili olduğunu otomatik olarak belirleyen bir sınıflandırma sistemi geliştirmektir.

Örneğin sistem;

- kredi raporlama problemlerini,
- borç tahsilatı şikâyetlerini,
- banka hesabı problemlerini,
- mortgage şikâyetlerini,
- öğrenci kredisi problemlerini

şikâyet metninin içeriğine göre otomatik olarak ilgili kategoriye yönlendirebilmektedir.

---

## 📊 Veri Seti

Projede **Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database** kullanılmıştır.

Ham veri seti:

- **17.324.137** şikâyet kaydı
- **16** orijinal değişken
- Yaklaşık **8.6 GB** CSV verisi
- **3.842.938** adet tüketici şikâyet metni içeren kayıt

Ham veri setinin tamamının belleğe yüklenmesi yerine büyük veri boyutu nedeniyle veriler **chunk-based processing** yaklaşımıyla parçalar hâlinde okunarak analiz edilmiştir.

### Kullanılan temel alanlar

- `Complaint ID`
- `Product`
- `Consumer complaint narrative`

Modelin hedef değişkeni finansal ürün/hizmet kategorisi, bağımsız değişkeni ise tüketicinin yazdığı şikâyet metnidir.

---

## 🔎 Veri Keşfi ve EDA

Keşifsel veri analizi aşamasında:

- toplam kayıt sayısı,
- şikâyet metni bulunan/bulunmayan kayıtlar,
- ürün kategorilerinin dağılımı,
- kategori dengesizliği,
- metin uzunlukları,
- tarihsel ürün kategorileri

incelenmiştir.

Şikâyet metni bulunan kayıtların dağılımı incelendiğinde veri setinin belirgin biçimde **dengesiz (imbalanced)** olduğu görülmüştür.

Özellikle `Credit Reporting` kategorisinin veri setinin önemli bir bölümünü oluşturması, model değerlendirme stratejisinde yalnızca Accuracy kullanılmamasının temel nedenlerinden biridir.

---

## 🧹 Veri Ön İşleme

Ham veri doğrudan model eğitiminde kullanılmamıştır.

Ön işleme sürecinde aşağıdaki işlemler gerçekleştirilmiştir:

1. Şikâyet metni bulunmayan kayıtlar çıkarıldı.
2. Tarihsel CFPB ürün kategorileri standartlaştırıldı.
3. Aynı şikâyet metninin farklı hedef kategorilerle eşleştiği çelişkili kayıtlar tespit edildi.
4. Çelişkili şikâyet metinleri veri setinden çıkarıldı.
5. Tekrarlanan şikâyet metinleri kaldırıldı.
6. İstatistiksel olarak aşırı az örneğe sahip kategoriler çıkarıldı.
7. Metinler küçük harfe dönüştürüldü.
8. URL ve HTML yapıları temizlendi.
9. Sayısal ve gereksiz özel karakterler kaldırıldı.
10. Fazla boşluklar normalize edildi.
11. Temizleme sonrasında anlamlı içerik barındırmayan çok kısa metinler filtrelendi.

Ön işleme sonunda:

**2.581.624 temiz ve benzersiz şikâyet kaydı** elde edildi.

Nihai problem **13 sınıflı bir metin sınıflandırma problemi** olarak ele alındı.

---

## 🏷️ Nihai Sınıflar

Model aşağıdaki 13 finansal ürün/hizmet kategorisini tahmin etmektedir:

- Credit Reporting
- Debt Collection
- Checking/Savings Account
- Mortgage
- Credit Card
- Credit Card/Prepaid Card
- Money Transfer
- Student Loan
- Vehicle Loan/Lease
- Payday/Personal Loan
- Prepaid Card
- Consumer Loan
- Debt/Credit Management

---

## 🧠 Metinlerin Sayısallaştırılması

Makine öğrenmesi algoritmalarının metinleri doğrudan işleyememesi nedeniyle şikâyet metinleri **TF-IDF (Term Frequency–Inverse Document Frequency)** yöntemiyle sayısal özelliklere dönüştürülmüştür.

Kullanılan temel TF-IDF parametreleri:

```python
TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.95,
    sublinear_tf=True
)
```

Bu yapı sayesinde hem tek kelimeler (**unigram**) hem de iki kelimelik ifadeler (**bigram**) modele özellik olarak sunulmuştur.

Özellik uzayı maksimum **50.000 özellik** ile sınırlandırılmıştır.

Veri sızıntısını (**data leakage**) önlemek amacıyla TF-IDF yalnızca eğitim verisi üzerinde öğrenilmiş (`fit`), test verisine ise yalnızca dönüşüm (`transform`) uygulanmıştır.

---

## 🧪 Modelleme Stratejisi

Temizlenmiş 2.581.624 kayıt içerisinden sınıf dağılımı korunarak **500.000 kayıtlık stratified örneklem** oluşturulmuştur.

Modelleme verisi:

| Veri | Gözlem Sayısı |
|---|---:|
| Temiz veri | 2.581.624 |
| Modelleme örneklemi | 500.000 |
| Eğitim verisi | 400.000 |
| Test verisi | 100.000 |

Train/Test ayrımı **%80 eğitim – %20 test** olacak şekilde ve sınıf oranları korunarak gerçekleştirilmiştir.

---

## 🤖 Kullanılan Modeller

Projede üç farklı klasik makine öğrenmesi algoritması karşılaştırılmıştır.

### Logistic Regression

Yüksek boyutlu ve seyrek TF-IDF matrisleriyle çalışabilen güçlü bir doğrusal sınıflandırma algoritması olması nedeniyle temel modellerden biri olarak kullanılmıştır.

### Linear SVM

Linear SVM, özellikle yüksek boyutlu metin sınıflandırma problemlerinde güçlü performans göstermesi nedeniyle projeye dahil edilmiştir.

TF-IDF tarafından oluşturulan 50.000 boyutlu seyrek özellik uzayında sınıflar arasında etkili karar sınırları oluşturabilmektedir.

### Multinomial Naive Bayes

Multinomial Naive Bayes, metin sınıflandırma problemlerinde yaygın kullanılan hızlı ve düşük hesaplama maliyetli olasılıksal bir algoritmadır.

Projede güçlü doğrusal modellerle hız/performans karşılaştırması yapabilmek amacıyla kullanılmıştır.

---

## 📈 Model Sonuçları

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Eğitim Süresi |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7961 | 0.5584 | **0.6778** | 0.6037 | 0.8071 | 401.04 sn |
| **Linear SVM** | **0.8181** | **0.5942** | 0.6266 | **0.6077** | **0.8214** | 350.51 sn |
| Multinomial Naive Bayes | 0.7621 | 0.5188 | 0.4752 | 0.4620 | 0.7578 | **1.17 sn** |

---

## 🏆 Model Seçimi

Nihai model olarak **Linear SVM** seçilmiştir.

Linear SVM:

- **%81,81 Accuracy**
- **0,6077 Macro F1**
- **0,8214 Weighted F1**

değerlerine ulaşarak genel performans açısından en dengeli sonucu üretmiştir.

Veri setindeki ciddi sınıf dengesizliği nedeniyle model seçiminde yalnızca Accuracy metriğine dayanılmamıştır.

Özellikle her sınıfa eşit önem veren **Macro F1**, temel değerlendirme ölçütlerinden biri olarak kullanılmıştır.

Logistic Regression daha yüksek Macro Recall üretmesine rağmen Linear SVM; Accuracy, Macro Precision, Macro F1 ve Weighted F1 açısından daha başarılı sonuç vermiştir.

---

## 🔍 Hata Analizi

Linear SVM için oluşturulan **Confusion Matrix** ve sınıf bazlı Classification Report incelendiğinde modelin özellikle:

- Credit Reporting
- Mortgage
- Student Loan
- Checking/Savings Account

kategorilerinde güçlü performans gösterdiği görülmüştür.

Buna karşılık `Credit Card` ile `Credit Card/Prepaid Card` kategorileri arasında belirgin bir sınıflandırma örtüşmesi bulunmaktadır.

Bu durum, iki kategoride kullanılan finansal terminolojinin ve tüketici şikâyeti içeriklerinin birbirine oldukça benzer olmasıyla ilişkilendirilebilir.

`Consumer Loan` ve `Debt/Credit Management` gibi daha az örneğe sahip sınıflarda ise performansın düştüğü gözlemlenmiştir.

Bu sonuçlar, sınıf dengesizliğinin özellikle azınlık kategorilerinin öğrenilmesi üzerindeki etkisini göstermektedir.

---

## 🖥️ Streamlit Uygulaması

Eğitilen Linear SVM modeli bir **Streamlit web uygulamasına** entegre edilmiştir.

Uygulama üzerinden:

- proje özeti görüntülenebilir,
- EDA sonuçları incelenebilir,
- veri ön işleme süreci görüntülenebilir,
- üç modelin performansı karşılaştırılabilir,
- Linear SVM Confusion Matrix incelenebilir,
- sınıf bazlı Classification Report görüntülenebilir,
- yeni bir tüketici şikâyeti girilerek kategori tahmini yapılabilir.

Kullanıcı tarafından girilen yeni metin, eğitim sırasında kullanılan aynı temizleme fonksiyonundan geçirilmekte ve kayıtlı TF-IDF nesnesi kullanılarak özellik vektörüne dönüştürülmektedir.

Son aşamada kayıtlı Linear SVM modeli ilgili finansal ürün kategorisini tahmin etmektedir.

---

## 📁 Proje Yapısı

```text
proje/
│
├── app.py
├── README.md
├── clean_complaints.parquet
├── model_results.csv
│
├── models/
│   ├── linear_svm.pkl
│   └── tfidf.pkl
│
├── results/
│   ├── svm_confusion_matrix.png
│   └── svm_classification_report.csv
│
└── notebooks/
    ├── 01_EDA.ipynb
    ├── 02_Preprocessing.ipynb
    └── 03_Modeling.ipynb
```

> Büyük ham CFPB veri dosyasının boyutu nedeniyle `complaints.csv` GitHub deposuna dahil edilmemelidir.

---

## 🛠️ Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Linear SVM
- Multinomial Naive Bayes
- Matplotlib
- Joblib
- Streamlit
- Jupyter Notebook

---

## ▶️ Uygulamayı Çalıştırma

Projeyi klonladıktan sonra gerekli bağımlılıklar kurulmalıdır:

```bash
pip install -r requirements.txt
```

Ardından Streamlit uygulaması:

```bash
streamlit run app.py
```

komutuyla çalıştırılabilir.

---

## ⚠️ Projenin Sınırlılıkları

Çalışmanın sonuçları değerlendirilirken bazı sınırlılıkların dikkate alınması gerekmektedir.

CFPB veri setindeki finansal ürün kategorilerinin yıllar içerisinde değişmesi nedeniyle tarihsel kategoriler standartlaştırılmıştır. Bu işlem farklı dönemlerde kullanılan bazı kategoriler arasında semantik örtüşme oluşturabilir.

Ayrıca veri setinde ciddi sınıf dengesizliği bulunmaktadır. Bu nedenle yüksek örnek sayısına sahip kategoriler genel olarak daha başarılı öğrenilirken az temsil edilen sınıflarda performans düşmektedir.

Hesaplama maliyetini yönetebilmek amacıyla model eğitimi, temizlenmiş 2,58 milyon kaydın tamamı yerine sınıf dağılımını koruyan 500.000 kayıtlık bir örneklem üzerinde gerçekleştirilmiştir.

---

## 🚀 Gelecek Çalışmalar

Projenin ilerleyen sürümlerinde:

- gelişmiş sınıf dengeleme yöntemleri,
- model hiperparametre optimizasyonu,
- karakter tabanlı TF-IDF özellikleri,
- transformer tabanlı NLP modelleri,
- BERT tabanlı metin sınıflandırma,
- model açıklanabilirliği (XAI),
- güven skoru ve Top-N kategori önerileri

gibi yöntemlerle sistem geliştirilebilir.

---

## 📌 Sonuç

Bu çalışmada milyonlarca gerçek tüketici şikâyetinden oluşan büyük ölçekli bir veri seti üzerinde uçtan uca bir NLP sınıflandırma süreci gerçekleştirilmiştir.

Ham verinin işlenmesinden veri temizliğine, TF-IDF özellik çıkarımından makine öğrenmesi modellerinin karşılaştırılmasına ve modelin Streamlit üzerinden kullanılabilir hâle getirilmesine kadar tüm aşamalar tek bir proje içerisinde uygulanmıştır.

Elde edilen sonuçlarda **Linear SVM**, %81,81 doğruluk ve 0,6077 Macro F1 değeriyle karşılaştırılan modeller arasında en başarılı genel performansı göstermiş ve nihai sınıflandırma modeli olarak seçilmiştir.# Consumer Complaint Classification

## 📌 Proje Hakkında

Bu proje, ABD **Consumer Financial Protection Bureau (CFPB)** tarafından yayımlanan gerçek tüketici şikâyetlerini kullanarak, serbest metin biçimindeki şikâyetlerin ilgili finansal ürün ve hizmet kategorilerine otomatik olarak sınıflandırılmasını amaçlayan bir **Doğal Dil İşleme (NLP) ve Makine Öğrenmesi** çalışmasıdır.

Proje kapsamında milyonlarca tüketici şikâyeti analiz edilmiş, veri temizleme ve metin ön işleme süreçleri uygulanmış, metinler **TF-IDF** yöntemiyle sayısal özelliklere dönüştürülmüş ve üç farklı makine öğrenmesi algoritmasının performansı karşılaştırılmıştır.

En başarılı model, **Linear Support Vector Machine (Linear SVM)** olarak belirlenmiş ve eğitilen model bir **Streamlit uygulamasına** entegre edilerek yeni şikâyetlerin gerçek zamanlı olarak sınıflandırılabildiği bir arayüz geliştirilmiştir.

---

## 🎯 Projenin Amacı

Finans kuruluşlarına ulaşan yüksek hacimli müşteri şikâyetlerinin manuel olarak incelenmesi zaman ve insan kaynağı gerektirmektedir.

Bu projenin temel amacı, bir tüketicinin yazdığı şikâyet metninden hareketle şikâyetin hangi finansal ürün veya hizmet kategorisiyle ilişkili olduğunu otomatik olarak belirleyen bir sınıflandırma sistemi geliştirmektir.

Örneğin sistem;

- kredi raporlama problemlerini,
- borç tahsilatı şikâyetlerini,
- banka hesabı problemlerini,
- mortgage şikâyetlerini,
- öğrenci kredisi problemlerini

şikâyet metninin içeriğine göre otomatik olarak ilgili kategoriye yönlendirebilmektedir.

---

## 📊 Veri Seti

Projede **Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database** kullanılmıştır.

Ham veri seti:

- **17.324.137** şikâyet kaydı
- **16** orijinal değişken
- Yaklaşık **8.6 GB** CSV verisi
- **3.842.938** adet tüketici şikâyet metni içeren kayıt

Ham veri setinin tamamının belleğe yüklenmesi yerine büyük veri boyutu nedeniyle veriler **chunk-based processing** yaklaşımıyla parçalar hâlinde okunarak analiz edilmiştir.

### Kullanılan temel alanlar

- `Complaint ID`
- `Product`
- `Consumer complaint narrative`

Modelin hedef değişkeni finansal ürün/hizmet kategorisi, bağımsız değişkeni ise tüketicinin yazdığı şikâyet metnidir.

---

## 🔎 Veri Keşfi ve EDA

Keşifsel veri analizi aşamasında:

- toplam kayıt sayısı,
- şikâyet metni bulunan/bulunmayan kayıtlar,
- ürün kategorilerinin dağılımı,
- kategori dengesizliği,
- metin uzunlukları,
- tarihsel ürün kategorileri

incelenmiştir.

Şikâyet metni bulunan kayıtların dağılımı incelendiğinde veri setinin belirgin biçimde **dengesiz (imbalanced)** olduğu görülmüştür.

Özellikle `Credit Reporting` kategorisinin veri setinin önemli bir bölümünü oluşturması, model değerlendirme stratejisinde yalnızca Accuracy kullanılmamasının temel nedenlerinden biridir.

---

## 🧹 Veri Ön İşleme

Ham veri doğrudan model eğitiminde kullanılmamıştır.

Ön işleme sürecinde aşağıdaki işlemler gerçekleştirilmiştir:

1. Şikâyet metni bulunmayan kayıtlar çıkarıldı.
2. Tarihsel CFPB ürün kategorileri standartlaştırıldı.
3. Aynı şikâyet metninin farklı hedef kategorilerle eşleştiği çelişkili kayıtlar tespit edildi.
4. Çelişkili şikâyet metinleri veri setinden çıkarıldı.
5. Tekrarlanan şikâyet metinleri kaldırıldı.
6. İstatistiksel olarak aşırı az örneğe sahip kategoriler çıkarıldı.
7. Metinler küçük harfe dönüştürüldü.
8. URL ve HTML yapıları temizlendi.
9. Sayısal ve gereksiz özel karakterler kaldırıldı.
10. Fazla boşluklar normalize edildi.
11. Temizleme sonrasında anlamlı içerik barındırmayan çok kısa metinler filtrelendi.

Ön işleme sonunda:

**2.581.624 temiz ve benzersiz şikâyet kaydı** elde edildi.

Nihai problem **13 sınıflı bir metin sınıflandırma problemi** olarak ele alındı.

---

## 🏷️ Nihai Sınıflar

Model aşağıdaki 13 finansal ürün/hizmet kategorisini tahmin etmektedir:

- Credit Reporting
- Debt Collection
- Checking/Savings Account
- Mortgage
- Credit Card
- Credit Card/Prepaid Card
- Money Transfer
- Student Loan
- Vehicle Loan/Lease
- Payday/Personal Loan
- Prepaid Card
- Consumer Loan
- Debt/Credit Management

---

## 🧠 Metinlerin Sayısallaştırılması

Makine öğrenmesi algoritmalarının metinleri doğrudan işleyememesi nedeniyle şikâyet metinleri **TF-IDF (Term Frequency–Inverse Document Frequency)** yöntemiyle sayısal özelliklere dönüştürülmüştür.

Kullanılan temel TF-IDF parametreleri:

```python
TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.95,
    sublinear_tf=True
)
```

Bu yapı sayesinde hem tek kelimeler (**unigram**) hem de iki kelimelik ifadeler (**bigram**) modele özellik olarak sunulmuştur.

Özellik uzayı maksimum **50.000 özellik** ile sınırlandırılmıştır.

Veri sızıntısını (**data leakage**) önlemek amacıyla TF-IDF yalnızca eğitim verisi üzerinde öğrenilmiş (`fit`), test verisine ise yalnızca dönüşüm (`transform`) uygulanmıştır.

---

## 🧪 Modelleme Stratejisi

Temizlenmiş 2.581.624 kayıt içerisinden sınıf dağılımı korunarak **500.000 kayıtlık stratified örneklem** oluşturulmuştur.

Modelleme verisi:

| Veri | Gözlem Sayısı |
|---|---:|
| Temiz veri | 2.581.624 |
| Modelleme örneklemi | 500.000 |
| Eğitim verisi | 400.000 |
| Test verisi | 100.000 |

Train/Test ayrımı **%80 eğitim – %20 test** olacak şekilde ve sınıf oranları korunarak gerçekleştirilmiştir.

---

## 🤖 Kullanılan Modeller

Projede üç farklı klasik makine öğrenmesi algoritması karşılaştırılmıştır.

### Logistic Regression

Yüksek boyutlu ve seyrek TF-IDF matrisleriyle çalışabilen güçlü bir doğrusal sınıflandırma algoritması olması nedeniyle temel modellerden biri olarak kullanılmıştır.

### Linear SVM

Linear SVM, özellikle yüksek boyutlu metin sınıflandırma problemlerinde güçlü performans göstermesi nedeniyle projeye dahil edilmiştir.

TF-IDF tarafından oluşturulan 50.000 boyutlu seyrek özellik uzayında sınıflar arasında etkili karar sınırları oluşturabilmektedir.

### Multinomial Naive Bayes

Multinomial Naive Bayes, metin sınıflandırma problemlerinde yaygın kullanılan hızlı ve düşük hesaplama maliyetli olasılıksal bir algoritmadır.

Projede güçlü doğrusal modellerle hız/performans karşılaştırması yapabilmek amacıyla kullanılmıştır.

---

## 📈 Model Sonuçları

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Eğitim Süresi |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7961 | 0.5584 | **0.6778** | 0.6037 | 0.8071 | 401.04 sn |
| **Linear SVM** | **0.8181** | **0.5942** | 0.6266 | **0.6077** | **0.8214** | 350.51 sn |
| Multinomial Naive Bayes | 0.7621 | 0.5188 | 0.4752 | 0.4620 | 0.7578 | **1.17 sn** |

---

## 🏆 Model Seçimi

Nihai model olarak **Linear SVM** seçilmiştir.

Linear SVM:

- **%81,81 Accuracy**
- **0,6077 Macro F1**
- **0,8214 Weighted F1**

değerlerine ulaşarak genel performans açısından en dengeli sonucu üretmiştir.

Veri setindeki ciddi sınıf dengesizliği nedeniyle model seçiminde yalnızca Accuracy metriğine dayanılmamıştır.

Özellikle her sınıfa eşit önem veren **Macro F1**, temel değerlendirme ölçütlerinden biri olarak kullanılmıştır.

Logistic Regression daha yüksek Macro Recall üretmesine rağmen Linear SVM; Accuracy, Macro Precision, Macro F1 ve Weighted F1 açısından daha başarılı sonuç vermiştir.

---

## 🔍 Hata Analizi

Linear SVM için oluşturulan **Confusion Matrix** ve sınıf bazlı Classification Report incelendiğinde modelin özellikle:

- Credit Reporting
- Mortgage
- Student Loan
- Checking/Savings Account

kategorilerinde güçlü performans gösterdiği görülmüştür.

Buna karşılık `Credit Card` ile `Credit Card/Prepaid Card` kategorileri arasında belirgin bir sınıflandırma örtüşmesi bulunmaktadır.

Bu durum, iki kategoride kullanılan finansal terminolojinin ve tüketici şikâyeti içeriklerinin birbirine oldukça benzer olmasıyla ilişkilendirilebilir.

`Consumer Loan` ve `Debt/Credit Management` gibi daha az örneğe sahip sınıflarda ise performansın düştüğü gözlemlenmiştir.

Bu sonuçlar, sınıf dengesizliğinin özellikle azınlık kategorilerinin öğrenilmesi üzerindeki etkisini göstermektedir.

---

## 🖥️ Streamlit Uygulaması

Eğitilen Linear SVM modeli bir **Streamlit web uygulamasına** entegre edilmiştir.

Uygulama üzerinden:

- proje özeti görüntülenebilir,
- EDA sonuçları incelenebilir,
- veri ön işleme süreci görüntülenebilir,
- üç modelin performansı karşılaştırılabilir,
- Linear SVM Confusion Matrix incelenebilir,
- sınıf bazlı Classification Report görüntülenebilir,
- yeni bir tüketici şikâyeti girilerek kategori tahmini yapılabilir.

Kullanıcı tarafından girilen yeni metin, eğitim sırasında kullanılan aynı temizleme fonksiyonundan geçirilmekte ve kayıtlı TF-IDF nesnesi kullanılarak özellik vektörüne dönüştürülmektedir.

Son aşamada kayıtlı Linear SVM modeli ilgili finansal ürün kategorisini tahmin etmektedir.

---

## 📁 Proje Yapısı

```text
proje/
│
├── app.py
├── README.md
├── clean_complaints.parquet
├── model_results.csv
│
├── models/
│   ├── linear_svm.pkl
│   └── tfidf.pkl
│
├── results/
│   ├── svm_confusion_matrix.png
│   └── svm_classification_report.csv
│
└── notebooks/
    ├── 01_EDA.ipynb
    ├── 02_Preprocessing.ipynb
    └── 03_Modeling.ipynb
```

> Büyük ham CFPB veri dosyasının boyutu nedeniyle `complaints.csv` GitHub deposuna dahil edilmemelidir.

---

## 🛠️ Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Linear SVM
- Multinomial Naive Bayes
- Matplotlib
- Joblib
- Streamlit
- Jupyter Notebook

---

## ▶️ Uygulamayı Çalıştırma

Projeyi klonladıktan sonra gerekli bağımlılıklar kurulmalıdır:

```bash
pip install -r requirements.txt
```

Ardından Streamlit uygulaması:

```bash
streamlit run app.py
```

komutuyla çalıştırılabilir.

---

## ⚠️ Projenin Sınırlılıkları

Çalışmanın sonuçları değerlendirilirken bazı sınırlılıkların dikkate alınması gerekmektedir.

CFPB veri setindeki finansal ürün kategorilerinin yıllar içerisinde değişmesi nedeniyle tarihsel kategoriler standartlaştırılmıştır. Bu işlem farklı dönemlerde kullanılan bazı kategoriler arasında semantik örtüşme oluşturabilir.

Ayrıca veri setinde ciddi sınıf dengesizliği bulunmaktadır. Bu nedenle yüksek örnek sayısına sahip kategoriler genel olarak daha başarılı öğrenilirken az temsil edilen sınıflarda performans düşmektedir.

Hesaplama maliyetini yönetebilmek amacıyla model eğitimi, temizlenmiş 2,58 milyon kaydın tamamı yerine sınıf dağılımını koruyan 500.000 kayıtlık bir örneklem üzerinde gerçekleştirilmiştir.

---

## 🚀 Gelecek Çalışmalar

Projenin ilerleyen sürümlerinde:

- gelişmiş sınıf dengeleme yöntemleri,
- model hiperparametre optimizasyonu,
- karakter tabanlı TF-IDF özellikleri,
- transformer tabanlı NLP modelleri,
- BERT tabanlı metin sınıflandırma,
- model açıklanabilirliği (XAI),
- güven skoru ve Top-N kategori önerileri

gibi yöntemlerle sistem geliştirilebilir.

---

## 📌 Sonuç

Bu çalışmada milyonlarca gerçek tüketici şikâyetinden oluşan büyük ölçekli bir veri seti üzerinde uçtan uca bir NLP sınıflandırma süreci gerçekleştirilmiştir.

Ham verinin işlenmesinden veri temizliğine, TF-IDF özellik çıkarımından makine öğrenmesi modellerinin karşılaştırılmasına ve modelin Streamlit üzerinden kullanılabilir hâle getirilmesine kadar tüm aşamalar tek bir proje içerisinde uygulanmıştır.

Elde edilen sonuçlarda **Linear SVM**, %81,81 doğruluk ve 0,6077 Macro F1 değeriyle karşılaştırılan modeller arasında en başarılı genel performansı göstermiş ve nihai sınıflandırma modeli olarak seçilmiştir.