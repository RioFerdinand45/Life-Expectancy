# Ringkasan Kesesuaian Algoritma Klasifikasi dalam Machine Learning

## 1. Pendahuluan

Setiap algoritma klasifikasi memiliki asumsi, karakteristik, kelebihan,
dan keterbatasan yang berbeda. Pemilihan algoritma perlu
mempertimbangkan bentuk data, jumlah sampel, jumlah fitur, distribusi
kelas, hubungan antarfitur, kebutuhan interpretabilitas, serta sumber
daya komputasi.

Tidak ada algoritma yang selalu paling baik untuk seluruh dataset.
Kesesuaian awal berdasarkan teori tetap perlu diuji secara empiris
menggunakan pembagian data dan metrik evaluasi yang tepat.

## 2. Algoritma dan kondisi penggunaannya

### 2.1 Logistic Regression

**Prinsip:** model linear yang memperkirakan probabilitas kelas
menggunakan fungsi logistik. Untuk klasifikasi multiclass dapat
digunakan strategi yang sesuai, seperti multinomial atau one-vs-rest.

**Cocok ketika:** - Hubungan fitur dengan log-odds kelas relatif
linear. - Dibutuhkan model baseline yang cepat dan relatif mudah
diinterpretasikan. - Pengaruh fitur terhadap prediksi perlu
dianalisis. - Jumlah fitur cukup besar tetapi hubungan yang dipelajari
masih dapat direpresentasikan secara linear.

**Perlu diperhatikan:** pola non-linear yang kompleks mungkin tidak
tertangkap tanpa transformasi fitur atau rekayasa fitur. Regularisasi
dan penanganan multikolinearitas juga perlu dipertimbangkan.

**Rujukan:** dokumentasi Scikit-learn, User Guide, §1.1.11, "Logistic
Regression".

### 2.2 Decision Tree

**Prinsip:** membagi data secara bertahap berdasarkan fitur sehingga
menghasilkan aturan keputusan berbentuk pohon.

**Cocok ketika:** - Aturan keputusan perlu dijelaskan dalam bentuk
kondisi IF--THEN. - Data memiliki pola non-linear atau interaksi
fitur. - Dibutuhkan model yang dapat menangani fitur numerik dan
kategorikal setelah representasi data disiapkan dengan benar. -
Interpretabilitas satu model pohon menjadi prioritas.

**Perlu diperhatikan:** pohon yang terlalu dalam dapat mengalami
overfitting dan pohon tunggal dapat berubah akibat perubahan kecil pada
data. Batasi kedalaman, ukuran daun, atau gunakan pruning.

**Rujukan:** dokumentasi Scikit-learn, User Guide, §1.10, "Decision
Trees", terutama subbagian kelebihan dan kekurangan Decision Trees.

### 2.3 Random Forest

**Prinsip:** ensemble yang menggabungkan banyak Decision Tree yang
dilatih dengan randomisasi sampel dan fitur. Prediksi klasifikasi
digabungkan melalui voting.

**Cocok ketika:** - Data tabular memiliki pola non-linear dan interaksi
fitur. - Dibutuhkan model ensemble yang umumnya lebih stabil daripada
satu Decision Tree. - Banyak fitur tersedia dan hubungan antarfitur
tidak sederhana. - Dibutuhkan estimasi kepentingan fitur sebagai alat
eksplorasi.

**Perlu diperhatikan:** interpretasi keseluruhan model lebih sulit
daripada satu pohon; penggunaan memori dan waktu prediksi dapat
meningkat seiring jumlah pohon.

**Rujukan:** dokumentasi Scikit-learn, User Guide, §1.11.2.1, "Random
Forests".

### 2.4 K-Nearest Neighbors (KNN)

**Prinsip:** kelas suatu sampel diputuskan berdasarkan kelas mayoritas
dari sejumlah tetangga terdekat menurut metrik jarak.

**Cocok ketika:** - Kedekatan atau kemiripan antarobservasi memang
bermakna. - Batas keputusan berpotensi non-linear. - Dataset berukuran
kecil hingga menengah dan pencarian tetangga masih praktis. - Fitur
numerik telah diskalakan secara tepat.

**Perlu diperhatikan:** prediksi dapat mahal pada dataset besar; hasil
sensitif terhadap skala fitur, pemilihan metrik jarak, nilai k, noise,
dan dimensi fitur. Pada dimensi tinggi, jarak dapat menjadi kurang
informatif.

**Rujukan:** dokumentasi Scikit-learn, User Guide, §1.6, "Nearest
Neighbors".

### 2.5 Support Vector Machine (SVM)

**Prinsip:** mencari batas keputusan dengan margin maksimum. Kernel
memungkinkan SVM membangun batas keputusan non-linear.

**Cocok ketika:** - Dataset berukuran kecil hingga menengah dengan fitur
yang informatif. - Jumlah fitur relatif tinggi, termasuk situasi jumlah
fitur melebihi jumlah sampel. - Diperlukan batas keputusan linear atau
non-linear melalui kernel. - Scaling fitur dan tuning parameter dapat
dilakukan.

**Perlu diperhatikan:** SVM kernel dapat mahal untuk jumlah sampel yang
sangat besar. Pemilihan kernel dan parameter penting; interpretasi model
non-linear tidak sederhana. Estimasi probabilitas memerlukan kalibrasi
tambahan.

**Rujukan:** dokumentasi Scikit-learn, User Guide, §1.4, "Support Vector
Machines", khususnya "Advantages of Support Vector Machines" dan
"Disadvantages of Support Vector Machines".

### 2.6 Naive Bayes

**Prinsip:** klasifikasi probabilistik berdasarkan Teorema Bayes dengan
asumsi independensi kondisional antarfitur terhadap kelas.

**Cocok ketika:** - Dibutuhkan pelatihan dan prediksi yang relatif
cepat. - Data berupa teks atau representasi frekuensi kata. - Dibutuhkan
baseline probabilistik, termasuk pada data berdimensi tinggi. - Varian
Naive Bayes sesuai dengan tipe fitur.

**Varian utama:** - **Gaussian Naive Bayes:** fitur kontinu yang dapat
dimodelkan dengan distribusi Gaussian. - **Multinomial Naive Bayes:**
fitur hitungan/frekuensi, lazim pada klasifikasi teks. - **Bernoulli
Naive Bayes:** fitur biner. - **Complement Naive Bayes:** varian yang
dirancang untuk membantu klasifikasi teks, khususnya ketika distribusi
kelas tidak seimbang. - **Categorical Naive Bayes:** fitur kategorikal
diskret.

**Perlu diperhatikan:** asumsi independensi kondisional sering tidak
sepenuhnya terpenuhi. Probabilitas yang dihasilkan belum tentu
terkalibrasi dengan baik.

**Rujukan:** dokumentasi Scikit-learn, User Guide, §1.9, "Naive Bayes",
terutama §1.9.2--§1.9.5 untuk Multinomial, Complement, Bernoulli, dan
Categorical Naive Bayes.

### 2.7 Gradient Boosting

**Prinsip:** membangun model secara bertahap; model berikutnya diarahkan
untuk memperbaiki kesalahan model sebelumnya melalui optimasi fungsi
loss.

**Cocok ketika:** - Data berbentuk tabular dengan hubungan non-linear
dan interaksi fitur. - Performa prediksi menjadi prioritas dan tuning
dapat dilakukan. - Tersedia waktu komputasi untuk mengoptimalkan
learning rate, jumlah estimator, dan kompleksitas pohon.

**Perlu diperhatikan:** tuning parameter penting; pelatihan dapat lebih
lambat daripada metode bagging tertentu. Model yang terlalu kompleks
dapat overfit.

**Rujukan:** dokumentasi Scikit-learn, User Guide, §1.11.1, "Gradient
Boosting", termasuk pembahasan Histogram-Based Gradient Boosting.

### 2.8 XGBoost

**Prinsip:** implementasi gradient-boosted decision trees yang
menyediakan optimasi komputasi dan regularisasi.

**Cocok ketika:** - Data tabular memiliki pola dan interaksi fitur yang
kompleks. - Dibutuhkan model boosting dengan pengaturan regularisasi. -
Eksperimen dapat mencakup tuning parameter dan validasi yang konsisten.

**Perlu diperhatikan:** XGBoost bukan jaminan selalu unggul. Kinerja
bergantung pada dataset, preprocessing, validasi, dan tuning. Untuk
dataset kecil, model kompleks tetap berisiko overfit.

**Rujukan penelitian:** Shwartz-Ziv dan Armon (2022), "Tabular Data:
Deep Learning Is Not All You Need", bagian _Highlights_ dan hasil
eksperimen. Borisov et al. (2024), bagian evaluasi empiris dan
kesimpulan mengenai perbandingan model untuk data tabular.

### 2.9 AdaBoost

**Prinsip:** menggabungkan weak learners secara berurutan dengan
menaikkan perhatian pada sampel yang sebelumnya salah diklasifikasikan.

**Cocok ketika:** - Weak learner sederhana dapat digabungkan untuk
membentuk model yang lebih kuat. - Data relatif bersih dan kesalahan
tidak didominasi label salah atau noise ekstrem. - Dibutuhkan salah satu
pendekatan boosting sebagai pembanding.

**Perlu diperhatikan:** karena perhatian meningkat pada sampel yang
salah diklasifikasikan, data noisy atau salah label dapat mengganggu
proses pembelajaran.

**Rujukan:** dokumentasi Scikit-learn, User Guide, §1.11, "Ensemble
Methods", bagian AdaBoost.

### 2.10 Extra Trees

**Prinsip:** ensemble pohon yang menggunakan randomisasi lebih besar
dalam pemilihan titik pemisahan dibandingkan pendekatan pohon acak
tertentu.

**Cocok ketika:** - Data tabular memiliki banyak fitur. - Dibutuhkan
pembanding ensemble berbasis pohon. - Randomisasi tambahan berpotensi
membantu mengurangi varians.

**Perlu diperhatikan:** randomisasi dapat meningkatkan bias; hasil harus
dibandingkan dengan Random Forest atau boosting pada validasi yang sama.

**Rujukan:** dokumentasi Scikit-learn, User Guide, §1.11.2.2, "Extremely
Randomized Trees".

### 2.11 Linear Discriminant Analysis (LDA)

**Prinsip:** mencari kombinasi linear fitur untuk memisahkan kelas.
Dalam formulasi klasik, LDA mengasumsikan distribusi Gaussian per kelas
dengan matriks kovarians bersama.

**Cocok ketika:** - Fitur numerik dalam setiap kelas mendekati
distribusi Gaussian. - Matriks kovarians antarkelas relatif sama. -
Dibutuhkan model linear yang efisien dan/atau proyeksi diskriminan.

**Perlu diperhatikan:** asumsi distribusi dan kovarians perlu
dipertimbangkan. Estimasi kovarians dapat tidak stabil jika fitur banyak
dibandingkan jumlah sampel.

**Rujukan:** dokumentasi Scikit-learn, User Guide, §1.2, "Linear and
Quadratic Discriminant Analysis", terutama formulasi matematis LDA dan
QDA.

### 2.12 Quadratic Discriminant Analysis (QDA)

**Prinsip:** seperti LDA, tetapi mengizinkan setiap kelas memiliki
matriks kovarians sendiri sehingga batas keputusan dapat berbentuk
kuadratik.

**Cocok ketika:** - Distribusi fitur per kelas cukup mendekati
Gaussian. - Struktur kovarians antarkelas berbeda. - Batas keputusan
linear tidak cukup mewakili pemisahan kelas.

**Perlu diperhatikan:** QDA memerlukan estimasi kovarians untuk
masing-masing kelas sehingga dapat tidak stabil pada sampel sedikit atau
fitur berdimensi tinggi.

**Rujukan:** dokumentasi Scikit-learn, User Guide, §1.2, "Linear and
Quadratic Discriminant Analysis".

### 2.13 Multilayer Perceptron (MLP/ANN)

**Prinsip:** jaringan saraf berlapis yang mempelajari pemetaan
non-linear melalui bobot dan fungsi aktivasi.

**Cocok ketika:** - Hubungan fitur dan target kompleks dan non-linear. -
Data cukup untuk mempelajari parameter model. - Tersedia sumber daya
komputasi dan waktu untuk tuning. - Scaling fitur dan regularisasi dapat
diterapkan.

**Perlu diperhatikan:** MLP dapat overfit pada dataset kecil, memerlukan
tuning, dan relatif sulit diinterpretasikan. Pada data tabular,
bandingkan dengan tree ensemble; deep learning tidak otomatis lebih
baik.

**Rujukan penelitian:** Borisov et al. (2024), bagian arsitektur deep
learning untuk data tabular, evaluasi empiris, dan kesimpulan.

### 2.14 Convolutional Neural Network (CNN)

**Prinsip:** jaringan saraf yang menggunakan operasi konvolusi untuk
mempelajari pola lokal dan struktur spasial.

**Cocok ketika:** - Data berupa gambar atau citra. - Pola spasial lokal
penting, misalnya pengenalan objek atau klasifikasi citra medis. - Data
berupa sinyal atau representasi yang memiliki struktur lokal dan sesuai
untuk konvolusi.

**Perlu diperhatikan:** CNN bukan pilihan otomatis untuk tabel biasa
tanpa struktur spasial. Kebutuhan data, augmentasi, transfer learning,
dan komputasi perlu dipertimbangkan.

**Rujukan:** gunakan literatur khusus CNN/deep learning untuk klaim
teknis terperinci. Survei Borisov et al. (2024) berfokus pada data
tabular dan bukan sumber utama teori CNN.

### 2.15 RNN, LSTM, dan GRU

**Prinsip:** keluarga jaringan saraf untuk data berurutan. LSTM dan GRU
merupakan arsitektur recurrent yang dirancang untuk mempelajari
ketergantungan dalam urutan.

**Cocok ketika:** - Data memiliki urutan waktu atau sekuens yang
bermakna. - Tugas berupa klasifikasi urutan teks, sinyal, atau time
series. - Informasi sebelumnya memengaruhi interpretasi elemen
berikutnya.

**Perlu diperhatikan:** tidak tepat dipilih hanya karena dataset
memiliki banyak baris. Struktur urutan harus benar-benar ada. Bandingkan
dengan metode berbasis fitur dan arsitektur sekuens lain sesuai
kebutuhan.

**Rujukan:** diperlukan sumber khusus RNN/LSTM/GRU untuk pembahasan
arsitektur secara mendalam. Dokumentasi umum neural network Scikit-learn
bukan rujukan utama untuk seluruh arsitektur recurrent.

## 3. Matriks ringkas pemilihan algoritma

---

Kondisi data atau kebutuhan Algoritma yang layak diuji

---

Hubungan fitur dan log-odds relatif Logistic Regression
linear

Aturan keputusan perlu dijelaskan Decision Tree

Data tabular dan pola non-linear Random Forest

Data tabular kompleks dan boosting Gradient Boosting / XGBoost

Klasifikasi berdasarkan kedekatan KNN
data

Fitur berdimensi tinggi, sampel SVM
kecil--menengah

Klasifikasi teks berbasis frekuensi Multinomial / Complement Naive
Bayes

Fitur biner Bernoulli Naive Bayes

Fitur kontinu mendekati Gaussian Gaussian Naive Bayes

Fitur kategorikal diskret Categorical Naive Bayes

Gaussian per kelas, kovarians LDA
bersama

Gaussian per kelas, kovarians QDA
berbeda

Pola non-linear kompleks dan data MLP
memadai

Gambar/citra CNN

Urutan atau time series RNN / LSTM / GRU

---

Matriks ini adalah panduan awal, bukan aturan mutlak atau jaminan
algoritma tertentu akan memberikan skor terbaik.

## 4. Faktor dataset yang harus diperiksa

1.  **Jumlah sampel:** memengaruhi kestabilan estimasi dan kebutuhan
    komputasi, tetapi tidak ada ambang universal yang berlaku untuk
    semua algoritma.
2.  **Jumlah fitur:** fitur yang sangat banyak dapat meningkatkan risiko
    overfitting dan membuat jarak kurang informatif.
3.  **Jenis fitur:** numerik, kategorikal, teks, gambar, dan sekuens
    memerlukan representasi serta preprocessing berbeda.
4.  **Distribusi kelas:** kelas tidak seimbang perlu ditangani melalui
    strategi yang tepat, seperti class weighting, resampling pada data
    latih, atau penyesuaian threshold.
5.  **Hubungan fitur-target:** pola linear atau non-linear dapat
    membantu menentukan model kandidat.
6.  **Missing values:** penanganan nilai hilang perlu disesuaikan dengan
    algoritma dan dilakukan tanpa kebocoran informasi dari data uji.
7.  **Outlier dan noise:** dapat memengaruhi algoritma berbasis jarak,
    margin, atau pemfokusan pada sampel yang salah diklasifikasikan.
8.  **Skala fitur:** KNN, SVM, Logistic Regression, dan MLP umumnya
    sensitif terhadap skala; model pohon umumnya tidak memerlukan
    standardisasi.
9.  **Interpretabilitas dan komputasi:** pertimbangkan kebutuhan
    penjelasan model, waktu pelatihan, memori, dan latensi prediksi.

## 5. Evaluasi eksperimen

Untuk membuktikan kesesuaian algoritma pada dataset tertentu, lakukan
eksperimen dengan prosedur yang adil:

- Gunakan train/test split atau stratified split untuk klasifikasi,
  sesuai karakteristik dataset.
- Lakukan preprocessing dan seleksi fitur hanya berdasarkan data
  latih; gunakan pipeline untuk menghindari data leakage.
- Gunakan cross-validation pada data latih untuk pemilihan model dan
  tuning parameter.
- Pertahankan data uji sebagai evaluasi akhir yang tidak digunakan
  saat tuning.
- Bandingkan algoritma dengan metrik yang sesuai.

**Metrik yang dapat digunakan:** - **Accuracy:** proporsi seluruh
prediksi yang benar. - **Precision:** proporsi prediksi positif yang
benar. - **Recall:** proporsi data positif aktual yang berhasil
ditemukan. - **F1-score:** rata-rata harmonik precision dan recall. -
**ROC-AUC:** kemampuan pemeringkatan kelas positif terhadap negatif pada
berbagai threshold. - **Confusion matrix:** rincian prediksi benar dan
salah per kelas. - **Balanced accuracy / macro-F1:** berguna sebagai
pelengkap ketika distribusi kelas tidak seimbang.

Jangan memilih model hanya berdasarkan accuracy apabila kelas tidak
seimbang. Tentukan metrik utama sesuai konsekuensi kesalahan klasifikasi
dan tujuan penelitian.

## 6. Kesimpulan

Pemilihan algoritma klasifikasi harus didasarkan pada karakteristik
dataset dan tujuan penelitian. Logistic Regression dapat menjadi
baseline linear yang mudah diinterpretasikan; Decision Tree berguna
untuk aturan keputusan; Random Forest dan Gradient Boosting merupakan
kandidat kuat untuk banyak tugas tabular; SVM dapat sesuai untuk data
berdimensi tinggi; KNN bergantung pada kualitas ukuran jarak; Naive
Bayes berguna untuk klasifikasi probabilistik yang cepat, khususnya
teks; LDA dan QDA memiliki asumsi distribusi tertentu; sedangkan MLP,
CNN, dan RNN/LSTM/GRU dipilih ketika struktur dan kompleksitas data
sesuai dengan arsitekturnya.

Pernyataan "algoritma cocok" harus diperlakukan sebagai hipotesis
berbasis teori yang kemudian diuji pada dataset penelitian, bukan
sebagai jaminan performa.

## 7. Daftar pustaka dan lokasi rujukan

### Paper dan jurnal

1.  **Borisov, V., et al. (2024).** _Deep Neural Networks and Tabular
    Data: A Survey._ IEEE Transactions on Neural Networks and Learning
    Systems, 35(6), 7499--7519.\
    DOI: https://doi.org/10.1109/TNNLS.2022.3229161\
    **Bagian rujukan:** pembahasan arsitektur deep learning untuk data
    tabular, evaluasi empiris, dan kesimpulan. Digunakan untuk konteks
    perbandingan deep learning dengan metode tradisional pada data
    tabular.

2.  **Shwartz-Ziv, R., & Armon, A. (2022).** _Tabular Data: Deep
    Learning Is Not All You Need._ Information Fusion, 81, 84--90.\
    DOI: https://doi.org/10.1016/j.inffus.2021.11.011\
    **Bagian rujukan:** Highlights dan hasil eksperimen. Digunakan untuk
    mendukung pembahasan bahwa model deep learning tidak otomatis
    mengungguli XGBoost pada data tabular.

3.  **Khaldi, et al. (2025).** _In-Depth Comparison of Supervised
    Classification Models -- Performance and Adaptability to Practical
    Requirements._ International Journal of Advanced Computer Science
    and Applications, 16(8).\
    DOI: https://doi.org/10.14569/IJACSA.2025.0160862\
    **Bagian rujukan:** abstrak dan pembahasan perbandingan model.
    Digunakan sebagai sumber perbandingan beberapa algoritma supervised
    classification.\
4.  **Alshammari, et al. (2026).** _A Survey of Six Classical
    Classifiers, Including Algorithms, Methodological Characteristics,
    Foundational Variants, and Recent Advances._ Algorithms, 19(1),
    artikel 37.\
    DOI: https://doi.org/10.3390/a19010037\
    **Bagian rujukan:** Introduction dan pembahasan komparatif.
    Digunakan sebagai sumber survei algoritma klasik.\

### Dokumentasi teknis resmi

5.  **Scikit-learn developers.** _Scikit-learn User Guide._\
    URL: https://scikit-learn.org/stable/user_guide.html\
    **Bagian rujukan:**
    - §1.1.11 --- Logistic Regression.
    - §1.2 --- Linear and Quadratic Discriminant Analysis.
    - §1.4 --- Support Vector Machines.
    - §1.6 --- Nearest Neighbors.
    - §1.9 --- Naive Bayes.
    - §1.10 --- Decision Trees.
    - §1.11.1 --- Gradient Boosting.
    - §1.11.2.1 --- Random Forests.
    - §1.11.2.2 --- Extremely Randomized Trees.
    - §1.11 --- Ensemble Methods, termasuk AdaBoost.
    - §1.17 --- Neural Network Models (Supervised).
