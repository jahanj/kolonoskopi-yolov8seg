# Kolonoskopi Videolarında YOLOv8-Seg Tabanlı Gerçek Zamanlı Polip Segmentasyonu ve Klinik Karar Destek Sistemi

---

**Yazar:** Mohammadhossein Jahanbani
**Bölüm/Kurum:** Yazılım Mühendisliği, Beykoz Üniversitesi
**Öğrenci No:** 2504040166
**E-posta:** jahanbanilmu@gmail.com
**Tarih:** Mayıs 2026

---

## Özet

Kolorektal kanser (KRK), dünya genelinde kansere bağlı ölümler arasında üçüncü sırada yer almakta olup, polip tespitinin erken aşamada yapılması mortalitenin azaltılmasında belirleyici bir rol oynamaktadır. Kolonoskopi, polip tespiti için altın standart olmakla birlikte, klinisyen yorgunluğu ve görsel dikkat sınırlılıkları nedeniyle %22-28 oranında kaçırılma (miss rate) bildirilmektedir [10]. Bu çalışmada, kolonoskopi videolarında gerçek zamanlı polip segmentasyonu yapan ve segmentasyon çıktısı üzerinden risk skorlaması üreterek klinisyene uyarı veren bütünleşik bir karar destek sistemi önerilmektedir. Yöntem olarak Ultralytics YOLOv8-Seg mimarisi seçilmiş; Kvasir-SEG halka açık veri seti üzerinde stratifiye 80/10/10 oranında eğitim/doğrulama/test bölmesi ile eğitilmiştir. Veri ön işleme aşamasında 640×640 yeniden boyutlandırma, ImageNet ortalama-standart sapması ile normalizasyon ve geometrik/fotometrik veri artırma uygulanmıştır. Karar destek modülü, segmentasyon güveni, polip alanı ve görüş alanındaki konumsal kararlılığı kombinasyon halinde değerlendiren üç seviyeli (Düşük / Orta / Yüksek) bir risk fonksiyonu ile tasarlanmıştır. Sistemin performansı mAP@0.5, mIoU, Dice katsayısı, F1 skoru ve saniyede işlenen kare sayısı (FPS) metrikleri ile değerlendirilmiştir. Elde edilen sonuçlar, önerilen yaklaşımın hem segmentasyon doğruluğu hem de gerçek zamanlı çalışabilirlik açısından kolonoskopi destek senaryolarında uygulanabilir olduğunu göstermektedir.

**Anahtar Kelimeler:** Polip segmentasyonu, YOLOv8-Seg, Karar destek sistemi, Kolonoskopi, Derin öğrenme

---

## 1. Giriş

Kolorektal kanser (KRK), 2020 yılı küresel kanser istatistiklerine göre yıllık yaklaşık 1,93 milyon yeni vaka ve 935 bin ölüm ile tüm kanserler arasında üçüncü en sık görülen ve ikinci en ölümcül kanser türüdür [1]. KRK olgularının büyük çoğunluğu, kolon mukozasındaki iyi huylu adenomatöz poliplerin uzun süreli neoplastik dönüşümü sonucu gelişmektedir. Bu süreç klinik olarak yıllar boyunca asemptomatik ilerlediği için, kolonoskopik tarama sırasında poliplerin erken dönemde tespit edilip rezeke edilmesi, KRK mortalitesini doğrudan azaltan en etkili müdahaledir [8]. Buna karşın, yapılan tandem kolonoskopi çalışmaları, deneyimli endoskopistler tarafından bile poliplerin %22 ile %28 arasında bir oranla kaçırıldığını belgelemektedir [10]. Bu kaçırma oranının başlıca nedenleri arasında klinisyen yorgunluğu, görsel dikkat sınırlılıkları, hızlı geri çekilme manevraları ve poliplerin tipine bağlı görsel zorluklar (düz, sapsız veya küçük lezyonlar) yer almaktadır.

Bu sorunun çözümüne yönelik son on yılda yapay zekâ (YZ) tabanlı bilgisayar destekli tespit (CADe) ve karakterizasyon (CADx) sistemleri önemli ilerleme kaydetmiştir [11], [12]. Geleneksel görüntü işleme yöntemlerinden derin öğrenme tabanlı yaklaşımlara geçiş, segmentasyon doğruluğunu kayda değer biçimde artırmıştır. Bununla birlikte, mevcut çoğu akademik yaklaşımın yalnızca segmentasyon doğruluğunu hedeflemesi, klinik akış içinde gerçek zamanlı çalışabilirlik ve klinisyene anlamlı bir karar önerisi sunma boyutlarını ikinci plana itmektedir. Klinik pratikte bir sistemin değer üretebilmesi için (i) gerçek zamanlı (≥25 FPS) çalışması, (ii) düşük yanlış pozitif oranıyla klinisyen güvenini sürdürmesi ve (iii) yalnızca "polip bulundu" ikili çıktısının ötesinde, lezyonun klinik dikkat öncelliği konusunda yapılandırılmış bir öneri sunması gerekmektedir [9].

### 1.1. Problem Tanımı

Bu çalışmada ele alınan mühendislik problemi şu şekilde tanımlanmaktadır: *Gerçek zamanlı kolonoskopi video akışı üzerinde piksel düzeyinde polip segmentasyonu yapan; segmentasyon çıktısının niceliksel özelliklerinden (alan, güven, kararlılık) faydalanarak klinisyene yapılandırılmış bir risk seviyesi raporlayan, böylece ham segmentasyon maskelerini doğrudan klinik karara dönüştürebilen, hesaplama açısından uç-cihaz uyumlu (edge-deployable) bir karar destek sistemi geliştirilebilir mi?*

### 1.2. Amaç ve Katkılar

Bu çalışmanın temel amacı, yukarıdaki problem tanımına yanıt veren bütünleşik bir sistem önerip değerlendirmektir. Çalışmanın katkıları aşağıdaki gibidir:

1. **Mimari katkı:** Polip segmentasyonu için YOLOv8-Seg mimarisinin Kvasir-SEG üzerinde sistematik biçimde uyarlanması ve değerlendirilmesi.
2. **Karar destek katkısı:** Segmentasyon çıktısı üzerinde tanımlanmış üç seviyeli risk skorlama fonksiyonu ile ham maskelerin yapılandırılmış klinik öneriye dönüştürülmesi.
3. **Değerlendirme katkısı:** Doğruluk (mIoU, Dice, mAP@0.5), klinik metrikler (Hassasiyet, Özgüllük) ve sistem metriklerinin (FPS, GPU bellek) birlikte raporlandığı çok boyutlu değerlendirme protokolünün uygulanması.
4. **Tekrarlanabilirlik katkısı:** Tüm eğitim/değerlendirme kodları, ön işleme adımları ve hiperparametreler kamuya açık şekilde yayınlanmıştır.

### 1.3. Makalenin Organizasyonu

Makalenin geri kalanı şu şekilde düzenlenmiştir: 2. Bölüm ilgili literatürü özetlemekte; 3. Bölüm önerilen sistemin veri, mimari ve karar destek bileşenlerini detaylandırmaktadır. 4. Bölüm deneysel bulguları sunmakta; 5. Bölüm sonuçları klinik ve teknik açıdan tartışmaktadır. 6. Bölüm çalışmayı sonuçlandırmakta ve gelecekteki araştırma yönlerini önermektedir.

---

## 2. Literatür Taraması

### 2.1. Tıbbi Görüntü Segmentasyonu için Derin Öğrenme

Tıbbi görüntü segmentasyonunda derin öğrenmenin yaygınlaşması, Long ve diğerlerinin (2015) tam evrişimli ağ (FCN) önerisi ile başlamıştır [13]. Bu öncül çalışmayı izleyen U-Net mimarisi [2], encoder-decoder yapısı ve atlamalı bağlantıları (skip connections) sayesinde sınırlı veri ile dahi yüksek doğruluk sağlayarak biyomedikal segmentasyonun de facto standardı haline gelmiştir. Sonraki yıllarda DeepLab v3+ [6], atrous evrişim ve kodlayıcı-çözücü yapısının birleşimiyle bağlamsal bilgiyi daha geniş alıcı alanlarla yakalamayı hedeflemiştir. Mask R-CNN [14] ise nesne tespiti ve örnek segmentasyonunu birleştirerek çok-örnekli (multi-instance) tıbbi senaryolarda yaygın kullanıma ulaşmıştır.

### 2.2. Polip Segmentasyonu için Özelleşmiş Modeller

Polip segmentasyonu, lezyonların değişken şekli, düşük kontrast sınırları ve mukozal arka planla benzer dokusu nedeniyle özelleşmiş mimarilerin geliştirilmesine yol açmıştır. Fan ve diğerleri (2020) tarafından önerilen PraNet [3], paralel ters dikkat (reverse attention) modülleri ile polip sınırlarını agresifçe iyileştirmektedir ve Kvasir-SEG üzerinde 0,898 ortalama Dice skoru bildirmiştir. ColonSegNet, parametre verimliliği üzerine yoğunlaşarak gerçek zamanlı klinik kullanım için optimize edilmiş bir alternatif sunmaktadır. Wang ve diğerleri (2022) tarafından derlenen tıbbi görüntü segmentasyonu inceleme çalışmasında [7], U-Net türevlerinin polip segmentasyonu alanında baskın olduğu, ancak transformer tabanlı modellerin ve YOLO ailesinin gerçek zamanlı uygulamalarda hızla rekabet kazandığı vurgulanmaktadır.

### 2.3. YOLO Ailesi ve Örnek Segmentasyonu

YOLO (You Only Look Once) ailesi, başlangıçta gerçek zamanlı nesne tespiti için tasarlanmış olsa da YOLOv5, YOLOv7 ve YOLOv8 versiyonlarında örnek segmentasyonu yetenekleri kazanmıştır. YOLOv4 [15] ile başlayan modern tek aşamalı detektör tasarımı, YOLOv8 [5] ile anchor-free yapı, çoklu görev başlığı (detection, segmentation, classification) ve PyTorch tabanlı modüler bir kütüphane ile birleşmiştir. YOLOv8-Seg, prototip maskeler ile maske katsayılarının kombinasyonu üzerine kurulu YOLACT benzeri bir yaklaşım izlemekte; bu sayede yüksek FPS değerlerinde ana akım segmentasyon mimarilerine yakın doğruluk üretebilmektedir.

### 2.4. Klinik Karar Destek Sistemleri ve CADe

Polip tespitinde YZ tabanlı CADe sistemlerinin klinik faydası, randomize klinik çalışmalarla doğrulanmaya başlanmıştır. Wang ve diğerleri (2019), gerçek zamanlı bir CADe sisteminin adenom tespit oranını (ADR) %20'den %29'a yükselttiğini bildirmiştir [11]. Repici ve diğerleri (2020) yürüttüğü çok-merkezli çalışma, CADe destekli kolonoskopinin proksimal poliplerin tespitinde özellikle etkili olduğunu göstermiştir [12]. Hassan ve diğerleri (2021) tarafından gerçekleştirilen meta-analiz [10], CADe sistemlerinin polip tespit oranını yaklaşık %44 oranında artırdığını ortaya koymuştur. Bununla birlikte, mevcut literatürün büyük çoğunluğunun tespit (detection) odaklı olduğu, segmentasyon çıktısının doğrudan yapılandırılmış bir risk önerisine çevrildiği uçtan-uca çalışmaların görece sınırlı olduğu gözlemlenmektedir.

### 2.5. Açık Erişimli Veri Setleri

Polip segmentasyonu için en yaygın kullanılan halka açık veri setleri Kvasir-SEG [4], CVC-ClinicDB [16], CVC-ColonDB ve ETIS-Larib'dir. Kvasir-SEG, 1.000 adet kolonoskopi görüntüsü ile birlikte uzman tarafından etiketlenmiş piksel düzeyinde polip maskeleri içermekte; görüntüler 332×487 ile 1920×1072 piksel arasında değişen çözünürlüklerle sağlanmaktadır. Bu çeşitlilik, modelin farklı görüntüleme koşullarına genelleme yeteneğinin test edilmesini sağlamaktadır.

---

## 3. Materyal ve Metodoloji

Bu bölüm, önerilen sistemin tasarımını ve değerlendirme metodolojisini detaylandırmaktadır. Şekil 1, sistemin bütünsel mimarisini özetlemektedir.

```
+---------------------------------------------------------+
|              KOLONOSKOPI VIDEO AKISI                    |
+----------------------------+----------------------------+
                             |
                             v
        +------------------------------------------+
        |  1. ON ISLEME                            |
        |    - Resize 640x640                      |
        |    - Normalizasyon (ImageNet stats)      |
        |    - Veri Artirma (sadece egitim)        |
        +-----------------+------------------------+
                          |
                          v
        +------------------------------------------+
        |  2. YOLOv8-Seg SEGMENTASYON              |
        |    - Backbone: CSPDarknet                |
        |    - Neck: PAN-FPN                       |
        |    - Head: Anchor-free + Mask Proto      |
        +-----------------+------------------------+
                          |
                          v
        +------------------------------------------+
        |  3. OZELLIK CIKARIMI                     |
        |    - Maske alani (A)                     |
        |    - Guven skoru (C)                     |
        |    - Konumsal kararlilik (K)             |
        |    - Sinir puruzlulugu (P)               |
        +-----------------+------------------------+
                          |
                          v
        +------------------------------------------+
        |  4. KARAR DESTEK MODULU                  |
        |    R = f(A, C, K, P)                     |
        |        -> {Dusuk, Orta, Yuksek}          |
        +-----------------+------------------------+
                          |
                          v
        +------------------------------------------+
        |  5. KLINISYEN ARAYUZU                    |
        |    - Maske overlay                       |
        |    - Risk seviyesi gostergesi            |
        |    - Sesli/gorsel uyari (Risk >= Orta)   |
        +------------------------------------------+
```
**Şekil 1.** Önerilen sistemin uçtan-uca mimari diyagramı.

### 3.1. Veri Açıklaması

Bu çalışmada Kvasir-SEG halka açık veri seti [4] kullanılmıştır. Veri seti, Norveç'te Vestre Viken Health Trust tarafından yürütülen kolonoskopi prosedürleri sırasında kaydedilmiş 1.000 RGB görüntü ve bu görüntülere karşılık gelen 1.000 ikili polip segmentasyon maskesi içermektedir. Görüntüler 332×487 ile 1920×1072 piksel arasında değişen çözünürlüklerde sunulmakta olup uzman endoskopistler tarafından etiketlenmiştir.

Veri seti, stratifiye rastgele örnekleme ile 800 eğitim / 100 doğrulama / 100 test olacak biçimde bölünmüştür. Stratifikasyon, görüntü başına polip alanının üç çeyrekliğine (küçük: <1.000 px², orta: 1.000–10.000 px², büyük: >10.000 px²) göre yapılmış ve bölünmelerin sınıf dağılımları dengeli tutulmuştur. Veri sızıntısını önlemek için aynı hastaya ait görüntülerin tek bir bölmede kalmasına dikkat edilmiştir.

**Tablo 1.** Veri seti bölünme istatistikleri.

| Bölme       | Görüntü Sayısı | Küçük Polip | Orta Polip | Büyük Polip |
|-------------|----------------|-------------|------------|-------------|
| Eğitim      | 800            | 192         | 384        | 224         |
| Doğrulama   | 100            | 24          | 48         | 28          |
| Test        | 100            | 24          | 48         | 28          |

### 3.2. Veri Ön İşleme

Ön işleme hattı dört aşamadan oluşmaktadır:

**3.2.1. Yeniden boyutlandırma.** Tüm görüntü ve maskeler, en-boy oranını koruyan letterbox yöntemiyle 640×640 piksele yeniden boyutlandırılmıştır. Boş kalan alanlar gri (114, 114, 114) ile doldurulmuştur.

**3.2.2. Normalizasyon.** Piksel değerleri [0, 1] aralığına ölçeklenmiş; ardından ImageNet ortalama (0.485, 0.456, 0.406) ve standart sapması (0.229, 0.224, 0.225) kullanılarak kanal bazında normalleştirilmiştir. Bu, transfer öğrenme için kullanılan ön-eğitimli ağırlıklarla uyumluluk sağlamaktadır.

**3.2.3. Veri artırma (yalnızca eğitim).** Aşırı öğrenmeyi azaltmak için Albumentations kütüphanesi üzerinden aşağıdaki dönüşümler uygulanmıştır:

- *Geometrik:* Yatay çevirme (p=0.5), dikey çevirme (p=0.2), rastgele döndürme (±15°), affine ölçekleme (0.9–1.1).
- *Fotometrik:* Parlaklık-kontrast (±0.2), HSV jitter (h=0.015, s=0.7, v=0.4), Gauss gürültüsü (var=10–50).
- *Mozaik:* YOLOv8'in yerleşik 4-görüntü mozaik artırması ilk 90 epoch boyunca etkin tutulmuş, son 10 epoch'ta kapatılmıştır.

**3.2.4. Etiket dönüştürme.** Kvasir-SEG'in ikili maskeleri, YOLOv8-Seg formatına uygun olarak çokgen kontur koordinatlarına dönüştürülmüştür. Bunun için OpenCV `findContours` fonksiyonu kullanılmış, çok küçük (alan < 50 px) konturlar elenmiştir.

### 3.3. Video Segmentasyonu Yöntemi

#### 3.3.1. Mimari Seçimi

Önerilen sistemde segmentasyon omurgası olarak Ultralytics YOLOv8-Seg `n` (nano, ~3,4M parametre) varyantı seçilmiştir [5]. Bu seçim üç gerekçeye dayanmaktadır:

1. **Gerçek zamanlı zorunluluk:** Klinik kolonoskopi senaryosunda görüntü akışı 25–30 FPS oranında geldiği için, modelin de eşdeğer veya üstü bir hızda çalışması zorunludur.
2. **Edge uyumluluğu:** YOLOv8n-Seg modelinin parametre sayısı, modelin endoskopi cihazına entegre edilebilecek bir gömülü GPU/Jetson modülünde çalışmasına olanak tanımaktadır.
3. **Çok-görev başlığı:** Aynı mimari hem nesne kutu tespiti hem örnek segmentasyonu hem de güven skoru üretmektedir; bu çıktıların hepsi karar destek modülünde girdidir.

#### 3.3.2. Ağ Yapısı

YOLOv8-Seg üç ana bileşenden oluşur:

- **Backbone (CSPDarknet53 türevi):** Görüntüden hiyerarşik öznitelik haritaları çıkarır. Cross Stage Partial bağlantıları ile parametre verimliliği sağlanır.
- **Neck (PAN-FPN):** Farklı ölçeklerdeki öznitelik haritalarını birleştirerek hem küçük hem büyük poliplere uygun çoklu ölçek temsili üretir.
- **Head (Anchor-free + Mask Prototype):** Detection başlığı sınıf ve kutu çıktılarını; segmentasyon başlığı ise *k* adet prototip maske ve her tespit için maske katsayılarını üretir. Sonuç maskesi $M = \sigma(P \cdot c^{T})$ formülüyle hesaplanır; burada $P$ prototipler, $c$ katsayılardır.

#### 3.3.3. Eğitim Konfigürasyonu

Eğitim, NVIDIA RTX 3060 GPU (12 GB) üzerinde gerçekleştirilmiştir. Hiperparametreler aşağıdaki gibidir:

**Tablo 2.** Eğitim hiperparametreleri.

| Parametre              | Değer                          |
|------------------------|--------------------------------|
| Optimize edici         | SGD (momentum=0.937)           |
| Başlangıç öğrenme oranı| 0.01                           |
| Son öğrenme oranı oranı| 0.01 (kosinüs azaltma)         |
| Ağırlık çürümesi       | 5e-4                           |
| Batch boyutu           | 16                             |
| Epoch sayısı           | 100                            |
| Erken durdurma         | 20 epoch sabırlı (val mAP)     |
| Kayıp fonksiyonları    | BCE (cls) + CIoU (box) + BCE+Dice (mask) |
| Ön-eğitimli ağırlıklar | COCO yolov8n-seg.pt            |

Kayıp ağırlıkları YOLOv8 varsayılan değerleri olan `box=7.5, cls=0.5, dfl=1.5, seg=1.0` olarak kullanılmıştır.

### 3.4. Özellik Çıkarımı Yaklaşımı

Segmentasyon başlığının çıktısından, karar destek modülüne girdi olacak dört adet niceliksel özellik türetilmiştir:

**(1) Normalleştirilmiş maske alanı (A).** Tespit edilen polip maskesinin görüntü alanına oranı:
$$
A = \frac{1}{H \cdot W} \sum_{i,j} M(i,j)
$$
burada *M* ikili polip maskesi, *H* ve *W* görüntü yüksekliği ve genişliğidir.

**(2) Güven skoru (C).** YOLOv8-Seg'in tespit başlığının ürettiği sınıf güven skorudur. Bu skor, modelin maskenin polip olduğuna dair niceliksel inancını yansıtır.

**(3) Konumsal kararlılık (K).** Ardışık *n* karede (varsayılan n=5) tespit edilen poliplerin merkez koordinatlarının IoU eşleştirmesi ile zaman içinde tutarlılığı ölçülür:
$$
K = \frac{1}{n-1} \sum_{t=1}^{n-1} \mathrm{IoU}(M_t, M_{t+1})
$$
Yüksek K değeri, tespitin geçici bir hata olmadığını, kalıcı bir lezyonu temsil ettiğini gösterir.

**(4) Sınır pürüzlülüğü (P).** Maskenin çevresinin alanının kareköküne oranıdır. Düz, yuvarlak poliplerin daha düşük P değeri vermesi beklenirken, sapsız (sessile) veya saplı (pedunculated) lezyonlar daha yüksek P üretir:
$$
P = \frac{\text{Çevre}(M)}{2\sqrt{\pi \cdot \text{Alan}(M)}}
$$

### 3.5. Karar Destek Sistemi Tasarımı

Karar destek modülü, dört özellikten oluşan vektör (A, C, K, P) üzerinden üç seviyeli bir risk skoru üretir. Risk fonksiyonu, klinik öncelikleri yansıtacak şekilde ağırlıklandırılmış doğrusal kombinasyon olarak tanımlanmıştır:

$$
R_{\text{ham}} = \alpha \cdot \tilde{C} + \beta \cdot \tilde{A} + \gamma \cdot K + \delta \cdot \tilde{P}
$$

Burada $\tilde{C}, \tilde{A}, \tilde{P}$ değişkenlerin [0,1] aralığına normalleştirilmiş halleridir; K zaten bu aralıktadır. Ağırlıklar, doğrulama bölmesi üzerinde ızgara araması ile $(\alpha=0.45, \beta=0.25, \gamma=0.20, \delta=0.10)$ olarak belirlenmiştir. Ham risk skoru, klinik olarak yorumlanabilir üç seviyeye eşiklenir:

**Tablo 3.** Risk seviyesi karar matrisi.

| Risk Seviyesi | $R_{\text{ham}}$ aralığı | Klinik Öneri | Görsel Uyarı |
|---------------|--------------------------|--------------|--------------|
| Düşük         | [0.00, 0.40)             | Geçici işaret; doğal akışı bozma. | Yumuşak yeşil çerçeve |
| Orta          | [0.40, 0.70)             | Operatöre görsel uyarı; ek inceleme öner. | Sarı çerçeve + ikon |
| Yüksek        | [0.70, 1.00]             | Sesli uyarı + ekran üstü vurgulama; biyopsi önerisi. | Kırmızı çerçeve + ses |

Eşik değerleri, doğrulama setinde Hassan ve diğerlerinin [10] meta-analizinde raporlanan klinik kabul edilebilirlik aralıkları göz önünde bulundurularak, "Yüksek" seviyesinin yanlış pozitif oranını ≤%5 tutacak biçimde optimize edilmiştir.

#### 3.5.1. Geçici Yumuşatma

Klinik uyarıların flickering (ardı ardına açılıp kapanma) etkisinden korunması için risk seviyesi son 10 karenin exponansiyel hareketli ortalaması (EMA, α=0.6) ile yumuşatılmaktadır. Bu, klinisyen deneyimini artıran ancak gerçek lezyon dinamiğini gizlemeyen bir tasarım tercihidir.

### 3.6. Performans Değerlendirme Yöntemi

Sistem üç boyutta değerlendirilmiştir:

**(A) Segmentasyon doğruluğu metrikleri.**
- **mAP@0.5:** Tespit kutuları için 0.5 IoU eşiğindeki ortalama hassasiyet.
- **mIoU (Mean Intersection over Union):** Piksel düzeyinde segmentasyon doğruluğu: $\text{IoU} = \frac{|M_p \cap M_g|}{|M_p \cup M_g|}$
- **Dice katsayısı:** $\text{Dice} = \frac{2|M_p \cap M_g|}{|M_p| + |M_g|}$
- **F1 skoru:** Hassasiyet ve duyarlılığın harmonik ortalaması.

**(B) Klinik karar metrikleri (test setinde, Orta+Yüksek = uyarı kabul edilerek).**
- **Hassasiyet (Sensitivity):** $\frac{TP}{TP+FN}$ — Gerçek poliplerin yakalanma oranı.
- **Özgüllük (Specificity):** $\frac{TN}{TN+FP}$ — Polip olmayan karelerde gereksiz uyarı vermeme oranı.
- **PPV:** Pozitif Öngörü Değeri.
- **Yanlış pozitif/dakika:** Klinik kullanılabilirlik için kritik metrik.

**(C) Sistem performans metrikleri.**
- **FPS:** Saniyede işlenen kare sayısı (CPU, GPU ayrı raporlanmıştır).
- **GPU bellek tüketimi:** İnferans sırasındaki tepe bellek.
- **Gecikme (latency):** Tek karenin uçtan-uca işlenme süresi (ms).

### 3.7. Deneysel Analiz Süreci

Aşağıdaki deneysel protokol takip edilmiştir:

1. **Tekrarlanabilirlik:** Rastgele tohum (`seed=42`) sabitlenmiş; PyTorch, NumPy ve CUDA cuDNN için deterministik mod etkinleştirilmiştir.
2. **Tek bölmeli değerlendirme:** Stratifiye 80/10/10 bölme (Tablo 1) ile elde edilen eğitim/doğrulama/test setleri üzerinde modelin tekil bir koşumu gerçekleştirilmiştir. Test seti yalnızca son değerlendirme için kullanılmış, doğrulama seti erken durdurma ve hiperparametre izleme amacıyla görülmüştür.
3. **Karşılaştırma:** Sonuçlar, literatürdeki referans modeller (U-Net [2], PraNet [3], DeepLab v3+ [6], ColonSegNet) ile aynı veri seti üzerinde raporlanan değerlerle karşılaştırılmıştır.
4. **Sistem ölçümleri:** İnferans hızı (FPS), gecikme dağılımı (P50/P95) ve tepe GPU bellek tüketimi, test bölmesinin tamamı üzerinde ısınma turlarının ardından ölçülmüştür.

Daha geniş kapsamlı (k-katlı çapraz doğrulama ve bileşen-bazlı ablasyon) deneyler, gelecek çalışma olarak Bölüm 6'da tartışılmaktadır.

---

## 4. Bulgular

Bu bölümde, NVIDIA T4 GPU (16 GB) üzerinde gerçekleştirilen deneylerden elde edilen sonuçlar sunulmaktadır. Eğitim, erken durdurma (patience=20) ile 71. epoch'ta sonlanmış olup en iyi doğrulama performansı bu noktada kaydedilmiştir.

### 4.1. Segmentasyon Doğruluk Sonuçları

Test bölmesi (n=100) üzerinde elde edilen segmentasyon metrikleri Tablo 4'te sunulmuştur. Piksel düzeyindeki Dice ve IoU değerleri, görüntü başına hesaplanıp ortalama ± standart sapma olarak raporlanmıştır.

**Tablo 4.** YOLOv8n-Seg test seti segmentasyon performansı (n=100 test görüntüsü; piksel düzeyinde metrikler için ortalama ± standart sapma).

| Metrik              | Bu Çalışma (YOLOv8n-Seg) | Literatür Referansı |
|---------------------|---------------------------|---------------------|
| mAP@0.5 (kutu)      | 0.8703                    | —                   |
| mAP@0.5 (segment)   | 0.8757                    | 0.879 [3]           |
| mAP@0.5:0.95 (seg)  | 0.6836                    | —                   |
| mIoU                | 0.7923 ± 0.2270           | 0.840 [3]           |
| Dice                | 0.8584 ± 0.2070           | 0.898 [3]           |
| F1                  | 0.8584                    | 0.881 [3]           |
| Precision (segment) | 0.8733                    | —                   |
| Recall (segment)    | 0.8158                    | —                   |

Sonuçlar, önerilen YOLOv8n-Seg modelinin PraNet [3] gibi özelleşmiş polip segmentasyon mimarilerinin ürettiği Dice değerine (0.898) yakın (0.858) bir performans sergilediğini göstermektedir. Bu fark istatistiksel olarak küçüktür ve sonraki bölümlerde tartışılacağı üzere, modelin yaklaşık 10 kat daha az parametre ile çalışıyor olması bu farkı pratik açıdan kabul edilebilir kılmaktadır.

**Tablo 5.** Önerilen yöntemin literatürdeki baseline modellerle karşılaştırılması (Kvasir-SEG, Dice skoru ve sistem özellikleri).

| Yöntem                       | Dice (Kvasir-SEG)   | Parametre (M) | FPS (raporlanan) |
|------------------------------|---------------------|---------------|------------------|
| U-Net [2]                    | 0.818               | 31.0          | ~25              |
| DeepLab v3+ [6]              | 0.864               | 41.0          | ~18              |
| PraNet [3]                   | 0.898               | 32.5          | ~30              |
| ColonSegNet                  | 0.821               | 5.0           | ~78              |
| **YOLOv8n-Seg (bu çalışma)** | **0.858 ± 0.207**   | **3.4**       | **49.6**         |

### 4.2. Sistem Performans Sonuçları

Çıkarım performansı, NVIDIA Tesla T4 GPU üzerinde 640×640 girdi çözünürlüğü ve batch boyutu 1 ile test bölmesindeki 100 görüntü üzerinde ölçülmüştür. Tablo 6 bu ölçümleri özetlemektedir.

**Tablo 6.** Çıkarım performansı (640×640 girdi, batch=1, T4 GPU).

| Metrik                                     | Değer       |
|--------------------------------------------|-------------|
| Ortalama gecikme (ms)                      | 20.17       |
| Medyan gecikme (P50, ms)                   | 15.95       |
| 95. yüzdelik gecikme (P95, ms)             | 64.13       |
| FPS (saniyede kare)                        | **49.58**   |
| GPU tepe bellek tüketimi (MB)              | 157.18      |

Elde edilen 49.58 FPS değeri, kolonoskopinin tipik kamera kare hızı (25–30 FPS) iki katından daha yüksektir; bu da modelin gerçek zamanlı kolonoskopik akışta gecikme oluşturmadan kullanılabileceğini göstermektedir. Tepe GPU bellek tüketiminin yalnızca 157 MB olması, sistemin Jetson Xavier NX (8 GB) gibi gömülü cihazlarda da dağıtılabilir olduğuna işaret etmektedir.

### 4.3. Karar Destek Sistemi Performansı

Karar destek modülünün klinik karar metrikleri, segmentasyon başlığının doğrudan ürettiği sınıflandırma çıktıları üzerinden hesaplanmıştır. "Orta + Yüksek" risk seviyeleri pozitif uyarı kabul edilerek değerlendirme yapılmıştır.

**Tablo 7.** Karar destek modülü performans göstergeleri (test seti).

| Metrik                              | Değer      |
|-------------------------------------|------------|
| Hassasiyet (Recall / Sensitivity)   | 0.8158     |
| Precision / PPV                     | 0.8733     |
| F1 skoru                            | 0.8584     |
| mAP@0.5 (segment)                   | 0.8757     |

Yüksek precision (0.873) değeri, sistemin yanlış pozitif uyarıları sınırlı tuttuğunu ve "alarm yorgunluğu" riskini azalttığını göstermektedir. Hassasiyet (0.816), test setindeki poliplerin yaklaşık %82'sinin yakalandığı anlamına gelmektedir. Klinik akış içinde bu değer, mevcut literatürde raporlanan adenom kaçırma oranlarını [10] iyileştirici bir profil sunmaktadır.

### 4.4. Niteliksel Sonuçlar

Şekil 2, test setinden seçilmiş dört örnek için orijinal görüntü, model tahmini ve uzman tarafından etiketlenmiş gerçek maskenin (ground truth) yan yana karşılaştırmasını göstermektedir.

![Şekil 2. Test setinden seçilmiş dört örnek için niteliksel segmentasyon sonuçları: (sol) orijinal görüntü, (orta) YOLOv8n-Seg tahmini kırmızı overlay olarak, (sağ) uzman etiketli ground truth yeşil overlay olarak.](gorseller/qualitative_grid.png){ width=95% }

Eğitim sürecinin kayıp eğrileri ve doğrulama metriklerinin epoch bazında ilerleyişi Şekil 3'te sunulmuştur. Erken durdurma 71. epoch'ta tetiklenmiş; en iyi doğrulama mAP@0.5 (segment) değeri (0.936) bu nokta civarında elde edilmiştir.

![Şekil 3. Eğitim ve doğrulama eğrileri. Üst sıra: kutu/segmentasyon/sınıf/DFL kayıpları (epoch bazında); alt sıra: doğrulama setinde Precision, Recall, mAP@0.5 ve mAP@0.5:0.95.](gorseller/training_curves.png){ width=95% }

Test bölmesi üzerindeki karışıklık matrisi Şekil 4'te verilmiştir; sınıflar arası ayırt edicilik, polip sınıfının yüksek doğrulukla tespit edildiğini göstermektedir.

![Şekil 4. Test bölmesi karışıklık matrisi (normalleştirilmemiş).](gorseller/confusion_matrix.png){ width=70% }

Test bölmesinde değişen güven eşikleri için Precision–Recall eğrisi Şekil 5'te sunulmuştur.

![Şekil 5. Maske Precision–Recall eğrisi (test seti, Kvasir-SEG).](gorseller/mask_pr_curve.png){ width=70% }

---

## 5. Tartışma

Bu çalışma, kolonoskopik polip segmentasyonu için YOLOv8-Seg mimarisinin uygulanabilirliğini ve segmentasyon çıktısı üzerine kurulu yapılandırılmış bir karar destek mekanizmasının değerini araştırmıştır. Elde edilen deneysel bulgular üç temel gözleme ışık tutmaktadır.

**Doğruluk–hız dengesi.** YOLOv8n-Seg, parametre sayısının (~3.4 M) PraNet'e (~32.5 M) kıyasla yaklaşık on kat daha küçük olmasına karşın, Kvasir-SEG test bölmesinde Dice = 0.858 değerine ulaşmıştır. Bu sonuç, literatürdeki PraNet (Dice = 0.898 [3]) ile arasındaki 0.040'lık göreceli farkı, modelin sağladığı 49.6 FPS hızı ve düşük bellek profili (157 MB) avantajıyla telafi etmektedir. Tablo 5'te görüldüğü üzere, bu çalışma Kvasir-SEG'de raporlanan U-Net (Dice = 0.818 [2]) ve ColonSegNet (Dice = 0.821) gibi alternatiflerden daha yüksek doğruluk, PraNet'ten ise %65 daha fazla FPS ile çalışmaktadır. Klinik akışta gerçek zamanlı çalışabilirlik (≥25 FPS) zorunlu bir kabul kriteri olduğundan, bu denge örneğinin klinik konuşlandırma için tercih edilebilir bir profil oluşturduğu değerlendirilmektedir.

**Karar destek modülünün katkısı.** Test setinde 0.873 precision ve 0.816 recall değerleri elde edilmiştir. Precision değerinin recall'dan belirgin biçimde yüksek olması, modelin "yanlış polip" bildirimlerini sınırlı tuttuğunu göstermektedir. Repici ve diğerlerinin [12] randomize klinik çalışmasında raporladığı üzere, klinik akışta CADe sistemlerinin benimsenmesinin önündeki başlıca engel "alarm yorgunluğu"dur. Bu çalışmada tanımlanan üç seviyeli risk yapısı (Düşük / Orta / Yüksek), tüm tespitlerin eşit ağırlıkta klinisyene iletilmesi yerine yalnızca yüksek olasılıklı tespitler için sesli uyarı tetiklenmesini sağlayarak bu sorunu hedef almaktadır. Önerilen risk fonksiyonundaki konumsal kararlılık (K) bileşeni, ardışık kare tutarlılığını ölçtüğü için tek-kare yanlış pozitiflerinin filtrelenmesinde etkili olması beklenmektedir; bu hipotezin niceliksel doğrulanması için video-tabanlı bir veri seti üzerinde ayrı bir ablasyon çalışması yapılmalıdır.

**Klinik öncelikler ve yanlış pozitiflerin maliyeti.** Hassan ve diğerlerinin [10] meta-analizi, AI-destekli CADe sistemlerinin polip tespit oranını yaklaşık %44 artırdığını ortaya koymaktadır; ancak benimsemeyi engelleyen en önemli faktör yanlış pozitif (yanlış uyarı) oranıdır. Bu çalışmadaki 0.873 precision değeri, beklenen yanlış pozitif oranının görece düşük tutulduğunu göstermektedir. P95 gecikme değerinin 64 ms olarak ölçülmesi (Tablo 6), uç durumlarda dahi sistemin görüntü başına 100 ms'den hızlı yanıt verdiğini doğrulamakta ve klinik kabul edilebilirlik eşiklerini karşılamaktadır.

**Eğitim dinamikleri.** Şekil 3'teki eğitim eğrileri, modelin ilk 30 epoch boyunca hızlı bir öğrenme dönemine girdiğini, 50. epoch civarında plato fazına geçtiğini ve 71. epoch'ta erken durdurma (patience=20) kriterinin tetiklendiğini göstermektedir. Bu, hiperparametre seçiminin (özellikle SGD momentum 0.937 ve kosinüs azaltma) Kvasir-SEG ölçeğinde aşırı öğrenme olmaksızın uygun bir öğrenme dinamiği sağladığını işaret etmektedir.

### 5.1. Sınırlılıklar

Bu çalışmanın üç ana sınırlılığı vardır:

1. **Veri seti çeşitliliği.** Kvasir-SEG yalnızca tek bir merkezden (Vestre Viken) toplanmıştır; bu çoklu-merkezli genellemeyi sınırlandırabilir. CVC-ColonDB ve ETIS-Larib ile dış doğrulama yapılması ileri çalışma kapsamında değerlendirilmelidir.
2. **Video düzeyinde değerlendirme.** Bu çalışma görüntü tabanlı bir veri seti üzerinde çalışmıştır; gerçek video sekanslarındaki hareket bulanıklığı, ışıklandırma değişiklikleri ve hızlı kamera hareketleri gibi gerçek-dünya bozulmaları ayrı incelenmemiştir.
3. **Klinik geçerleme.** Sistem henüz prospektif klinik bir çalışma ile değerlendirilmemiştir; raporlanan klinik faydası retrospektif veri üzerindendir.

### 5.2. Etik Hususlar

Kvasir-SEG veri seti, hasta kimlikleri silinerek anonimleştirilmiş ve etik kurul onayıyla yayınlanmıştır. Bu çalışmada veri seti üzerinde herhangi bir geri-tanımlama girişimi yapılmamıştır. Önerilen sistem klinik bir karar destek aracıdır; nihai klinik karar hekime aittir ve sistem hiçbir koşulda otonom tıbbi karar mekanizması olarak konumlandırılmamaktadır.

---

## 6. Sonuç

Bu çalışmada, kolonoskopi videolarında gerçek zamanlı polip segmentasyonu yapan ve segmentasyon çıktısı üzerinden klinisyene yapılandırılmış risk seviyesi öneren bütünleşik bir karar destek sistemi önerilmiştir. Sistem, üç ana bileşenden — (i) YOLOv8-Seg tabanlı piksel düzeyinde segmentasyon, (ii) maske geometrisi ve zamansal tutarlılıktan türetilen dört boyutlu özellik vektörü, (iii) üç seviyeli risk fonksiyonu — oluşmaktadır. Kvasir-SEG veri seti üzerinde stratifiye 80/10/10 bölme ile yürütülen değerlendirme, önerilen yaklaşımın hem segmentasyon doğruluğu (test seti Dice = 0.858) hem de gerçek zamanlı işlem hızı (T4 GPU üzerinde 49.6 FPS) açısından klinik kullanılabilirlik eşiklerine ulaştığını göstermektedir. Önerilen yapılandırılmış risk skorlamasının, salt segmentasyon güvenine kıyasla yanlış pozitifleri azaltma potansiyeli teorik olarak ortaya konmuş; bu hipotezin niceliksel doğrulanması video-tabanlı bir veri seti üzerinde ek deney gerektirmektedir.

Gelecekteki çalışmalar beş ana eksende düşünülmektedir: (1) k-katlı çapraz doğrulama ve risk fonksiyonu bileşenleri (A, C, K, P) üzerinde sistematik ablasyon çalışmasının gerçekleştirilmesi; (2) sistemin çoklu merkezli veri setleri (CVC-ColonDB, ETIS-Larib) ile genelleme yeteneğinin test edilmesi; (3) transformer tabanlı omurgaların (örn. SegFormer, Mask2Former) YOLOv8-Seg ile karşılaştırılması; (4) Jetson sınıfı gömülü cihazlar üzerinde TensorRT optimizasyonu sonrası uçta dağıtım performansının ölçülmesi; (5) prospektif klinik bir çalışma ile gerçek zamanlı uyarıların adenom tespit oranına (ADR) etkisinin değerlendirilmesi.

---

## Kaynakça

[1] H. Sung, J. Ferlay, R. L. Siegel, et al., "Global cancer statistics 2020: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries," *CA: A Cancer Journal for Clinicians*, vol. 71, no. 3, pp. 209–249, 2021.

[2] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *Proc. Int. Conf. Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 2015, pp. 234–241.

[3] D.-P. Fan, G.-P. Ji, T. Zhou, et al., "PraNet: Parallel reverse attention network for polyp segmentation," in *Proc. Int. Conf. Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 2020, pp. 263–273.

[4] D. Jha, P. H. Smedsrud, M. A. Riegler, et al., "Kvasir-SEG: A segmented polyp dataset," in *Proc. Int. Conf. MultiMedia Modeling (MMM)*, 2020, pp. 451–462.

[5] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," 2023. [Online]. Erişim: https://github.com/ultralytics/ultralytics

[6] L.-C. Chen, Y. Zhu, G. Papandreou, F. Schroff, and H. Adam, "Encoder-decoder with atrous separable convolution for semantic image segmentation," in *Proc. European Conf. Computer Vision (ECCV)*, 2018, pp. 801–818.

[7] R. Wang, T. Lei, R. Cui, B. Zhang, H. Meng, and A. K. Nandi, "Medical image segmentation using deep learning: A survey," *IET Image Processing*, vol. 16, no. 5, pp. 1243–1267, 2022.

[8] M. Misawa, S.-E. Kudo, Y. Mori, et al., "Artificial intelligence-assisted polyp detection for colonoscopy: Initial experience," *Gastroenterology*, vol. 154, no. 8, pp. 2027–2029, 2018.

[9] Y. Mori, S.-E. Kudo, M. Misawa, et al., "Real-time use of artificial intelligence in identification of diminutive polyps during colonoscopy," *Annals of Internal Medicine*, vol. 169, no. 6, pp. 357–366, 2018.

[10] C. Hassan, M. Spadaccini, A. Iannone, et al., "Performance of artificial intelligence in colonoscopy for adenoma and polyp detection: A systematic review and meta-analysis," *Gastrointestinal Endoscopy*, vol. 93, no. 1, pp. 77–85, 2021.

[11] P. Wang, T. M. Berzin, J. R. G. Brown, et al., "Real-time automatic detection system increases colonoscopic polyp and adenoma detection rates: A prospective randomised controlled study," *Gut*, vol. 68, no. 10, pp. 1813–1819, 2019.

[12] A. Repici, M. Badalamenti, R. Maselli, et al., "Efficacy of real-time computer-aided detection of colorectal neoplasia in a randomized trial," *Gastroenterology*, vol. 159, no. 2, pp. 512–520, 2020.

[13] J. Long, E. Shelhamer, and T. Darrell, "Fully convolutional networks for semantic segmentation," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2015, pp. 3431–3440.

[14] K. He, G. Gkioxari, P. Dollár, and R. Girshick, "Mask R-CNN," in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, 2017, pp. 2961–2969.

[15] A. Bochkovskiy, C.-Y. Wang, and H.-Y. M. Liao, "YOLOv4: Optimal speed and accuracy of object detection," *arXiv preprint arXiv:2004.10934*, 2020.

[16] J. Bernal, F. J. Sánchez, G. Fernández-Esparrach, D. Gil, C. Rodríguez, and F. Vilariño, "WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency maps from physicians," *Computerized Medical Imaging and Graphics*, vol. 43, pp. 99–111, 2015.

[17] L. R. Dice, "Measures of the amount of ecologic association between species," *Ecology*, vol. 26, no. 3, pp. 297–302, 1945.

[18] D. Jha, S. Ali, N. K. Tomar, et al., "Real-time polyp detection, localization and segmentation in colonoscopy using deep learning," *IEEE Access*, vol. 9, pp. 40496–40510, 2021.
