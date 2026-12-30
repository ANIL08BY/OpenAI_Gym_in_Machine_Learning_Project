# 🏥 OpenAI Gym in Machine Learning: MIMIC-III Clinical Sepsis RL & Decision Support

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-openai-gym-in-machine-learning-project.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/Anl08By/OpenAI_Gym_in_Machine_Learning_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/OpenAI_Gym_in_Machine_Learning_Project)

Bu proje, **MIMIC-III Klinik Yoğun Bakım Veri Seti (`asjad99/mimiciii`)** üzerinde hiçbir harici **API Key** veya yerel **ChromaDB** veritabanı klasörü taşıma gereksinimi olmadan çalışan uçtan uca bir **OpenAI Gym (`gymnasium`) Pekiştirmeli Öğrenme (`Q-Learning` & `Bellman Denklemi`), Boyut Küçültme (`PCA`), Çizge Kuramı (`NetworkX`) ve Derin Öğrenme (`ANN`) Klinik Karar Destek** uygulamasıdır.

---

## 🔗 Proje Bağlantıları

* **🚀 Streamlit Canlı Uygulama:** [https://anil-openai-gym-in-machine-learning-project.streamlit.app/](https://anil-openai-gym-in-machine-learning-project.streamlit.app/)
* **🤗 Hugging Face Model Deposu:** [https://huggingface.co/Anl08By/OpenAI_Gym_in_Machine_Learning_Project/tree/main](https://huggingface.co/Anl08By/OpenAI_Gym_in_Machine_Learning_Project/tree/main)
* **💻 GitHub Kaynak Kodu:** [https://github.com/ANIL08BY/OpenAI_Gym_in_Machine_Learning_Project](https://github.com/ANIL08BY/OpenAI_Gym_in_Machine_Learning_Project)
* **📊 Kaggle Veri Seti:** [MIMIC-III Clinical Database Demo](https://www.kaggle.com/datasets/asjad99/mimiciii)

---

## 🧠 Mimari ve Öne Çıkan Teknik Özellikler

1. **İlişkisel MIMIC-III Tablo Birleştirme ve Klinik Özellik Mühendisliği:**
   * `ICUSTAYS`, `ADMISSIONS`, `LABEVENTS`, `PRESCRIPTIONS` ve `DIAGNOSES_ICD` tabloları hasta yatış kimliği üzerinden birleştirilmiş; tekil `ID` ve ham zaman sütunları temizlenerek eksikler `median` ve `mode` ile tamamlanmıştır.
   * **Hastane Yatış Süresi (`hosp_stay_hours`)**, **Anormal Laboratuvar Oranı (`abnormal_lab_ratio`)**, **Günlük İlaç Yoğunluğu (`drugs_per_icu_day`)**, **Günlük Tetkik Yoğunluğu (`labs_per_icu_day`)** ve **Klinik Şiddet Skoru (`clinical_severity_score`)** türetilmiştir.
2. **Klinik Outlier Stratejisi ve `PCA(2)` Hasta Durum Uzayı:**
   * Septik şok ve çoklu organ yetmezliği yaşayan kritik yoğun bakım hastalarını kaybetmemek için sürekli değişkenlerde **1.5 × IQR Baskılama (`clip`)** uygulanmış; `normalize`, `scale` ve `PCA(2)` ile 4 klinik risk katmanının (`Stabil_Izlem`, `Orta_Risk`, `Yuksek_Sepsis_Riski`, `Kritik_Yogun_Bakim`) ayrışması görselleştirilmiştir.
3. **OpenAI Gym (`gymnasium`) `Q-Learning` ve `Bellman Denklemi`:**
   * Klasik `FrozenLake-v1` doğrulamasının yanı sıra gerçek MIMIC-III sağkalım geçişlerinden kurulan **16 Durum × 4 Tedavi Aksiyonlu (`Standart_Izlem`, `IV_Sivi_Destegi`, `Antibiyotik_Tedavisi`, `Kombine_Vazopresor_Yogun_Tedavi`) Klinik Sepsis Ortamında** optimal `Q_table` ve `Bellman` durum değer matrisi (`V`) eğitilmiştir.
4. **Çizge Kuramı (`NetworkX`) ve 5 Sağkalım Modeli:**
   * Yoğun bakım üniteleri (`MICU`, `SICU`, `CCU`, `CSRU`), risk katmanları ve tanılar arasındaki ağ `PageRank` ile analiz edilmiş; `StandardScaler` sonrası **`DecisionTreeClassifier`**, **`LogisticRegression`**, **`RandomForestClassifier`**, **`NLP_TFIDF_Pipeline`** ve **`ANN - Deep Learning`** sağkalım modelleri eğitilmiştir.
5. **Canlı Klinik RL Simülatörü:**
   * Streamlit arayüzü, Hugging Face `saved_models_gym_mimic/` alt klasöründen tüm RL ve ML/ANN nesnelerini otomatik indirir ve bellek içi TF-IDF kosinüs benzerliğiyle benzer yoğun bakım vakalarını eşleştirir.

---

## 📂 Depo Yapısı ve Kaydedilen Modeller (`saved_models_gym_mimic/`)

Hugging Face deposundaki `saved_models_gym_mimic/` klasöründe yer alan üretim dosyaları:

* `qtable_clinical_mimic.pkl` & `qtable_frozenlake.pkl` – MIMIC-III klinik sepsis ve klasik OpenAI Gym Q-tabloları
* `bellman_value_vector.pkl` – Bellman değer iterasyonu optimal durum değer vektörü
* `pca_model.pkl`, `standard_scaler.pkl`, `label_encoder.pkl` – Boyut indirgeme, ölçeklendirme ve etiket kodlama nesneleri
* `decision_tree_model.pkl`, `logistic_regression_model.pkl`, `random_forest_model.pkl`, `nlp_clinical_pipeline.pkl` – Geleneksel ML ve NLP sağkalım modelleri
* `ann_clinical_survival.keras` – Eğitilmiş Keras Yapay Sinir Ağı sağkalım modeli
* `analytics_summary.pkl` & `latest_clinical_agent_report.pkl` – Klinik katman özetleri, `NetworkX` tablosu ve ajan raporu

---

## ⚙️ Yerel Kurulum ve Çalıştırma

```bash
git clone https://github.com/ANIL08BY/OpenAI_Gym_in_Machine_Learning_Project.git
cd OpenAI_Gym_in_Machine_Learning_Project
pip install -r requirements.txt
streamlit run app.py
```

> **Bilgilendirme:** Bu proje açık kaynaklı MIMIC-III Demo verisi üzerinde eğitilmiş akademik bir pekiştirmeli öğrenme ve karar destek simülasyonudur; gerçek klinik tanı veya tedavi tavsiyesi yerine geçmez.