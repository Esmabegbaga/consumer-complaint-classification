import streamlit as st
import pandas as pd
import joblib
import re
import os


# --------------------------------------------------
# SAYFA AYARLARI
# --------------------------------------------------

st.set_page_config(
    page_title="CFPB Consumer Complaint Classifier",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# METİN TEMİZLEME
# --------------------------------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\bx+\b", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# --------------------------------------------------
# DOSYA YOLLARI
# --------------------------------------------------

PROJECT_DIR = "/Users/esmaninmac/Desktop/proje"

MODEL_DIR = os.path.join(
    PROJECT_DIR,
    "models"
)

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "linear_svm.pkl"
)

TFIDF_FILE = os.path.join(
    MODEL_DIR,
    "tfidf.pkl"
)

RESULTS_FILE = os.path.join(
    PROJECT_DIR,
    "model_results.csv"
)


# --------------------------------------------------
# MODELİ YÜKLE
# --------------------------------------------------

@st.cache_resource
def load_model():

    model = joblib.load(
        MODEL_FILE
    )

    tfidf = joblib.load(
        TFIDF_FILE
    )

    return model, tfidf


model, tfidf = load_model()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title(
    "CFPB NLP Projesi"
)

page = st.sidebar.radio(
    "Sayfa Seç",
    [
        "🏠 Proje Özeti",
        "📊 EDA",
        "🧹 Veri Ön İşleme",
        "🤖 Model Sonuçları",
        "🔮 Şikâyet Tahmini"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "TF-IDF + Machine Learning"
)


# --------------------------------------------------
# PROJE ÖZETİ
# --------------------------------------------------

if page == "🏠 Proje Özeti":

    st.title(
        "CFPB Tüketici Şikâyeti Sınıflandırma"
    )

    st.write(
        """
        Bu proje, Consumer Financial Protection Bureau
        (CFPB) tarafından yayımlanan gerçek tüketici
        şikâyetlerini kullanarak şikâyet metinlerini
        ilgili finansal ürün veya hizmet kategorisine
        otomatik olarak sınıflandırmayı amaçlamaktadır.
        """
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Ham Veri",
        "17.324.137"
    )

    col2.metric(
        "Metni Bulunan",
        "3.842.938"
    )

    col3.metric(
        "Temiz Veri",
        "2.581.624"
    )

    col4.metric(
        "Hedef Sınıf",
        "13"
    )

    st.divider()

    st.subheader(
        "Modelleme Veri Seti"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Stratified Örneklem",
        "500.000"
    )

    c2.metric(
        "Train",
        "400.000"
    )

    c3.metric(
        "Test",
        "100.000"
    )

    st.subheader(
        "Proje Akışı"
    )

    st.markdown(
        """
        **1. Veri Toplama**

        CFPB Consumer Complaint Database

        **2. Keşifsel Veri Analizi**

        Veri dağılımı, eksik değerler ve
        metin uzunluklarının incelenmesi

        **3. Veri Ön İşleme**

        Duplicate temizliği, kategori standardizasyonu
        ve metin temizleme

        **4. Feature Extraction**

        TF-IDF, unigram ve bigram özellikleri

        **5. Modelleme**

        Logistic Regression, Linear SVM ve
        Multinomial Naive Bayes

        **6. Değerlendirme**

        Accuracy, Precision, Recall,
        Macro F1 ve Weighted F1
        """
    )


# --------------------------------------------------
# EDA
# --------------------------------------------------

elif page == "📊 EDA":

    st.title(
        "Keşifsel Veri Analizi"
    )

    st.subheader(
        "Veri Hazırlama Sürecindeki Kayıt Sayıları"
    )

    process_df = pd.DataFrame(
        {
            "Aşama": [
                "Ham Veri",
                "Şikâyet Metni Bulunan",
                "Temiz Veri"
            ],
            "Kayıt": [
                17_324_137,
                3_842_938,
                2_581_624
            ]
        }
    )

    st.bar_chart(
        process_df,
        x="Aşama",
        y="Kayıt"
    )

    st.subheader(
        "500.000 Kayıtlık Modelleme Örneklemi"
    )

    class_data = {
        "Credit Reporting": 264541,
        "Debt Collection": 72335,
        "Checking/Savings Account": 38380,
        "Mortgage": 28360,
        "Credit Card": 22792,
        "Credit Card/Prepaid Card": 20077,
        "Money Transfer": 18948,
        "Student Loan": 12084,
        "Vehicle Loan/Lease": 10180,
        "Payday/Personal Loan": 7193,
        "Prepaid Card": 2246,
        "Consumer Loan": 1820,
        "Debt/Credit Management": 1044
    }

    class_df = pd.DataFrame(
        list(class_data.items()),
        columns=[
            "Kategori",
            "Kayıt"
        ]
    )

    st.bar_chart(
        class_df,
        x="Kategori",
        y="Kayıt"
    )

    st.info(
        """
        Veri setinde belirgin bir sınıf dengesizliği
        bulunmaktadır. Credit Reporting sınıfı
        örneklemin yaklaşık %52,9'unu oluşturmaktadır.

        Bu nedenle yalnızca Accuracy değil,
        Macro F1 ve sınıf bazlı Precision/Recall
        değerleri de değerlendirilmiştir.
        """
    )


# --------------------------------------------------
# VERİ ÖN İŞLEME
# --------------------------------------------------

elif page == "🧹 Veri Ön İşleme":

    st.title(
        "Veri Ön İşleme"
    )

    st.subheader(
        "Uygulanan İşlemler"
    )

    st.markdown(
        """
        1. Şikâyet metni olmayan kayıtların çıkarılması
        2. Ürün kategorilerinin standardize edilmesi
        3. Aynı metne sahip tekrarların incelenmesi
        4. Farklı hedeflere atanmış aynı metinlerin çıkarılması
        5. Duplicate metinlerin kaldırılması
        6. Çok az gözleme sahip sınıfların çıkarılması
        7. Çok kısa metinlerin kaldırılması
        8. Metinlerin küçük harfe çevrilmesi
        9. URL ve HTML ifadelerinin kaldırılması
        10. Sayı ve gereksiz karakterlerin temizlenmesi
        11. Fazla boşlukların kaldırılması
        """
    )

    st.success(
        "Temizlik sonunda 2.581.624 kullanılabilir kayıt elde edildi."
    )

    st.subheader(
        "TF-IDF Özellik Çıkarımı"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Maximum Feature",
        "50.000"
    )

    c2.metric(
        "N-Gram",
        "1 - 2"
    )

    c3.metric(
        "Train Matrisi",
        "400.000 × 50.000"
    )

    st.write(
        """
        TF-IDF dönüşümü yalnızca eğitim verisine
        fit edilmiştir. Test verisi yalnızca daha önce
        öğrenilen TF-IDF yapısı kullanılarak transform
        edilmiştir. Böylece data leakage önlenmiştir.
        """
    )


elif page == "🤖 Model Sonuçları":

    st.title("Model Karşılaştırması")

    st.write(
        """
        Bu bölümde, tüketici şikâyetlerini 13 farklı finansal ürün ve
        hizmet kategorisine sınıflandırmak amacıyla eğitilen üç farklı
        makine öğrenmesi modelinin performansları karşılaştırılmaktadır.

        Değerlendirme sürecinde yalnızca Accuracy değil; sınıf
        dengesizliğinin etkisini daha doğru değerlendirebilmek için
        Macro Precision, Macro Recall, Macro F1 ve Weighted F1
        metrikleri de dikkate alınmıştır.
        """
    )

    if os.path.exists(RESULTS_FILE):

        results = pd.read_csv(RESULTS_FILE)

        # --------------------------------------------------
        # GENEL SONUÇ TABLOSU
        # --------------------------------------------------

        st.subheader("Genel Performans Sonuçları")

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # EN İYİ MODEL
        # --------------------------------------------------

        best_model_row = results.loc[
            results["Macro F1"].idxmax()
        ]

        st.subheader("En Başarılı Model")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Model",
            best_model_row["Model"]
        )

        col2.metric(
            "Macro F1",
            f"{best_model_row['Macro F1']:.4f}"
        )

        col3.metric(
            "Accuracy",
            f"{best_model_row['Accuracy']:.4f}"
        )

        st.success(
            """
            Model karşılaştırmaları sonucunda Linear SVM, %81,81
            doğruluk (Accuracy), 0,6077 Macro F1 ve 0,8214 Weighted F1
            değerleriyle en yüksek genel sınıflandırma performansını
            göstermiştir.

            Veri setindeki belirgin sınıf dengesizliği nedeniyle model
            seçiminde yalnızca doğruluk oranı dikkate alınmamış; tüm
            sınıflara eşit önem veren Macro F1 metriği temel
            değerlendirme ölçütlerinden biri olarak kullanılmıştır.
            """
        )

        # --------------------------------------------------
        # MACRO F1 KARŞILAŞTIRMASI
        # --------------------------------------------------

        st.subheader("Macro F1 Karşılaştırması")

        st.write(
            """
            Macro F1, her sınıfın F1-score değerini eşit ağırlıkla
            değerlendirir. Bu nedenle özellikle dengesiz veri
            setlerinde modellerin az temsil edilen sınıflardaki
            performansını değerlendirmek açısından önemlidir.
            """
        )

        macro_chart = results[
            ["Model", "Macro F1"]
        ].set_index("Model")

        st.bar_chart(
            macro_chart
        )

        # --------------------------------------------------
        # ACCURACY KARŞILAŞTIRMASI
        # --------------------------------------------------

        st.subheader("Accuracy Karşılaştırması")

        st.write(
            """
            Accuracy, test veri setindeki toplam doğru tahminlerin tüm
            tahminlere oranını göstermektedir. Ancak veri setindeki
            sınıf dağılımının dengesiz olması nedeniyle bu metrik tek
            başına model seçimi için yeterli kabul edilmemiştir.
            """
        )

        accuracy_chart = results[
            ["Model", "Accuracy"]
        ].set_index("Model")

        st.bar_chart(
            accuracy_chart
        )

        # --------------------------------------------------
        # EĞİTİM SÜRELERİ
        # --------------------------------------------------

        st.subheader("Model Eğitim Süreleri")

        time_chart = results[
            ["Model", "Training Time (sec)"]
        ].set_index("Model")

        st.bar_chart(
            time_chart
        )

        st.info(
            """
            Hesaplama maliyeti açısından Multinomial Naive Bayes,
            1,17 saniyelik eğitim süresiyle açık ara en hızlı modeldir.
            Ancak bu hız avantajına karşılık özellikle az temsil edilen
            sınıflardaki tahmin performansı önemli ölçüde düşmektedir.

            Linear SVM daha yüksek hesaplama maliyetine sahip olmasına
            rağmen performans ve genelleme başarısı açısından daha
            dengeli sonuçlar üretmiştir.
            """
        )

        # --------------------------------------------------
        # CONFUSION MATRIX
        # --------------------------------------------------

        st.subheader("Linear SVM Confusion Matrix")

        st.write(
            """
            Karışıklık matrisi, gerçek sınıflar ile model tarafından
            tahmin edilen sınıfların dağılımını göstermektedir.

            Ana köşegen üzerindeki değerler doğru sınıflandırmaları,
            köşegen dışındaki değerler ise modelin hangi kategorileri
            birbiriyle karıştırdığını ifade etmektedir.
            """
        )

        confusion_path = os.path.join(
            PROJECT_DIR,
            "results",
            "svm_confusion_matrix.png"
        )

        if os.path.exists(confusion_path):

            st.image(
                confusion_path,
                use_container_width=True
            )

        else:

            st.warning(
                "Confusion Matrix görseli bulunamadı."
            )

        # --------------------------------------------------
        # SINIF BAZLI PERFORMANS
        # --------------------------------------------------

        st.subheader(
            "Linear SVM Sınıf Bazlı Performans"
        )

        st.write(
            """
            Aşağıdaki tablo, Linear SVM modelinin her finansal ürün
            kategorisi için Precision, Recall ve F1-score değerlerini
            göstermektedir.

            Bu değerlendirme, genel doğruluk oranının ötesine geçerek
            modelin her sınıf üzerindeki başarısının ayrı ayrı
            incelenmesini sağlamaktadır.
            """
        )

        report_path = os.path.join(
            PROJECT_DIR,
            "results",
            "svm_classification_report.csv"
        )

        if os.path.exists(report_path):

            report_df = pd.read_csv(
                report_path,
                index_col=0
            )

            st.dataframe(
                report_df.round(3),
                use_container_width=True
            )

        else:

            st.warning(
                "Classification report dosyası bulunamadı."
            )

        # --------------------------------------------------
        # HATA ANALİZİ
        # --------------------------------------------------

        st.subheader("Model Hata Analizi")

        st.markdown(
            """
            Modelin sınıf bazlı performansı incelendiğinde, gözlem
            sayısı yüksek ve metinsel örüntüleri daha belirgin olan
            kategorilerde daha güçlü sonuçlar elde edildiği
            görülmektedir.

            **Credit Reporting**, **Mortgage**, **Student Loan** ve
            **Checking/Savings Account** kategorileri modelin daha
            başarılı şekilde ayırt ettiği sınıflar arasındadır.

            Buna karşılık **Credit Card** ile
            **Credit Card/Prepaid Card** kategorileri arasında belirgin
            bir sınıflandırma örtüşmesi bulunmaktadır. Bu durum, iki
            kategoride kullanılan finansal terminolojinin ve tüketici
            şikâyeti içeriklerinin önemli ölçüde benzer olmasından
            kaynaklanabilir.

            **Consumer Loan** ve **Debt/Credit Management** gibi daha az
            gözleme sahip kategorilerde ise F1-score değerlerinin
            düştüğü görülmektedir. Bu sonuç, veri setindeki sınıf
            dengesizliğinin özellikle azınlık sınıflarının öğrenilmesini
            zorlaştırdığını göstermektedir.

            Sonuç olarak Linear SVM, genel sınıflandırma performansı
            açısından en başarılı model olarak belirlenmiştir. Bununla
            birlikte az temsil edilen sınıflardaki başarının
            artırılması, gelecekte uygulanabilecek yeniden örnekleme,
            sınıf ağırlıklandırma ve gelişmiş NLP yöntemleri açısından
            önemli bir iyileştirme alanı oluşturmaktadır.
            """
        )

        # --------------------------------------------------
        # MODEL SEÇİMİ SONUCU
        # --------------------------------------------------

        st.subheader("Sonuç")

        st.write(
            """
            Üç model birlikte değerlendirildiğinde Linear SVM;
            doğruluk, Macro F1, Weighted F1 ve sınıf bazlı genel
            performans açısından en dengeli sonuçları üretmiştir.

            Bu nedenle uygulamanın canlı şikâyet sınıflandırma
            bölümünde nihai tahmin modeli olarak Linear SVM
            kullanılmaktadır.
            """
        )

    else:

        st.error(
            "Model sonuçlarını içeren model_results.csv dosyası bulunamadı."
        )


# --------------------------------------------------
# ŞİKÂYET TAHMİNİ
# --------------------------------------------------

elif page == "🔮 Şikâyet Tahmini":

    st.title(
        "Şikâyet Kategorisi Tahmini"
    )

    st.write(
        """
        Aşağıdaki alana İngilizce bir tüketici
        şikâyeti yazın. Sistem şikâyeti TF-IDF ile
        dönüştürerek eğitilmiş Linear SVM modeliyle
        kategorisini tahmin edecektir.
        """
    )

    complaint = st.text_area(
        "Şikâyet metnini girin:",
        height=200,
        placeholder=(
            "Example: There are unauthorized "
            "transactions on my credit card..."
        )
    )

    predict_button = st.button(
        "Tahmin Et",
        type="primary"
    )

    if predict_button:

        if complaint.strip() == "":

            st.warning(
                "Lütfen bir şikâyet metni girin."
            )

        else:

            cleaned = clean_text(
                complaint
            )

            if len(cleaned) < 30:

                st.warning(
                    """
                    Şikâyet metni çok kısa.
                    Lütfen daha ayrıntılı
                    bir açıklama girin.
                    """
                )

            else:

                complaint_tfidf = tfidf.transform(
                    [cleaned]
                )

                prediction = model.predict(
                    complaint_tfidf
                )[0]

                st.success(
                    f"Tahmin edilen kategori: {prediction}"
                )

                st.subheader(
                    "Model Çıktısı"
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Tahmin",
                    prediction
                )

                col2.metric(
                    "Kullanılan Model",
                    "Linear SVM"
                )

                with st.expander(
                    "Temizlenmiş metni göster"
                ):

                    st.write(
                        cleaned
                    )