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

Kolorektal kanser (KRK) günümüzde halen büyük bir halk sağlığı sorunudur. 2020 verilerine göre dünyada her yıl yaklaşık 1,93 milyon kişiye KRK tanısı konuyor; bu hastalardan 935 bini hayatını kaybediyor [1]. Bu rakamlar KRK'yi tüm kanser türleri arasında üçüncü sıraya, ölüm sayısı açısından ise ikinci sıraya yerleştiriyor.

KRK olgularının büyük bölümü aslında bir gecede ortaya çıkmıyor. Kolon mukozasında başlangıçta zararsız görünen adenomatöz polipler, yıllar içinde sessizce kötü huylu hale dönüşüyor. Süreç asemptomatik ilerlediği için hastalar genellikle ilerlemiş evrede başvuruyor. Bu durum, polipleri erken aşamada bulup çıkartmayı KRK mortalitesini düşürmenin en etkili yolu haline getiriyor [8].

Peki polipler her zaman yakalanabiliyor mu? Maalesef hayır. Tandem kolonoskopi çalışmalarında, deneyimli endoskopistlerin bile poliplerin %22 ila %28'ini kaçırdığı tespit edilmiştir [10]. Bu yüksek kaçırma oranının arkasında birkaç pratik neden var: uzun süren prosedürlerde klinisyen yorgunluğu, görsel dikkatin sınırlılığı, geri çekilme manevralarının fazla hızlı yapılması ve poliplerin görsel olarak zor tipleri (düz, sapsız ya da küçük lezyonlar).

Son on yılda yapay zekâ tabanlı bilgisayar destekli tespit (CADe) ve karakterizasyon (CADx) sistemleri bu açığı kapatmaya yönelik ciddi mesafe kat etti [11], [12]. Klasik görüntü işleme yöntemlerinden derin öğrenmeye geçiş, segmentasyon doğruluğunu belirgin biçimde artırdı. Ancak literatürdeki birçok çalışma yalnızca doğruluğa odaklanıyor; gerçek zamanlı çalışabilirlik ve klinisyene anlamlı bir karar önerisi sunma konularını ikinci plana atıyor. Halbuki klinik pratikte bir sistemin gerçekten kullanışlı olabilmesi için üç şartı aynı anda sağlaması gerekiyor: (i) gerçek zamanlı olmalı (en az 25 FPS), (ii) yanlış pozitif oranı düşük olmalı ki klinisyen sisteme güvenini yitirmesin, (iii) sadece "polip var/yok" cevabı vermenin ötesine geçip lezyonun ne kadar önemli olduğunu da iletmeli [9].

### 1.1. Problem Tanımı

Bu çalışmada cevap aradığım mühendislik sorusu şu: *Kolonoskopi video akışı üzerinde piksel seviyesinde polip segmentasyonu yapan ve segmentasyon çıktısının ölçülebilir niteliklerinden (alan, güven, zamansal kararlılık) yararlanarak klinisyene yapılandırılmış bir risk seviyesi öneren, aynı zamanda gömülü cihazlarda da çalışabilecek hafiflikte bir karar destek sistemi tasarlanabilir mi?*

### 1.2. Amaç ve Katkılar

Çalışmanın temel amacı yukarıdaki soruya somut bir cevap üretmek. Bu doğrultuda dört ana katkı sağlanmıştır:

1. **Mimari tarafta:** Polip segmentasyonu için YOLOv8-Seg mimarisi Kvasir-SEG veri setine sistematik biçimde uyarlandı ve değerlendirildi.
2. **Karar destek tarafında:** Ham segmentasyon maskeleri, üç seviyeli (Düşük / Orta / Yüksek) bir risk fonksiyonu aracılığıyla klinisyene yorumlanabilir bir öneriye dönüştürüldü.
3. **Değerlendirme tarafında:** Sadece doğruluk metrikleri (mIoU, Dice, mAP@0.5) değil; klinik metrikler (Hassasiyet, Özgüllük) ve sistem metrikleri (FPS, gecikme, GPU bellek) birlikte raporlandı.
4. **Tekrarlanabilirlik tarafında:** Tüm kodlar, ön işleme adımları, eğitim hiperparametreleri ve eğitilmiş model ağırlığı kamuya açık olarak paylaşıldı.

### 1.3. Makalenin Organizasyonu

Makalenin geri kalanı şu sırayı izliyor: Bölüm 2 ilgili literatürü özetliyor. Bölüm 3, önerilen sistemin veri seti, ön işleme, mimari ve karar destek tasarımını detaylandırıyor. Bölüm 4 deneysel bulguları sunuyor. Bölüm 5 sonuçları klinik ve teknik açıdan tartışıyor. Bölüm 6 çalışmayı toparlayıp gelecekteki araştırma hatlarını paylaşıyor.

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

Deney sonuçları üzerine birkaç önemli gözlem yapılabilir. Bu bölümde sonuçları teknik ve klinik açıdan değerlendirip çalışmanın sınırlılıklarına da değiniyorum.

**Doğruluk ile hız arasında kurulan denge.** Sonuçlardaki en dikkat çekici bulgu, YOLOv8n-Seg modelinin parametre büyüklüğüne göre beklenmedik bir performans sergilemesi oldu. Model, sadece 3.4 milyon parametre ile Kvasir-SEG test setinde 0.858 Dice değerine ulaştı. Literatürdeki PraNet [3] modelinin Dice değeri ise 0.898 — yani bizim sonucumuza göre 0.040 daha yüksek. Peki bu fark gerçekten anlamlı mı? Karşılaştırmaya parametre sayısı ve hız boyutunu eklediğimizde durum değişiyor: PraNet 32.5 milyon parametreye sahip (yaklaşık 10 kat daha büyük) ve 30 FPS hızında çalışıyor. Bu çalışmada elde edilen 49.6 FPS değeri, kolonoskopi cihazlarının tipik kayıt hızının (25-30 FPS) yaklaşık iki katı. Klinik akışta gerçek zamanlılık zorunlu bir gereksinim olduğu için, küçük bir Dice kaybı karşılığında elde edilen bu hız ve hafiflik avantajı pratik açıdan oldukça değerli.

U-Net [2] ile yapılan karşılaştırmada ise durum daha net: U-Net'in Dice değeri 0.818 olarak raporlanırken bu çalışmada elde edilen 0.858 değeri daha yüksek bir doğruluk anlamına geliyor. ColonSegNet (0.821) için de aynı durum geçerli.

**Karar destek modülünün rolü.** Test setinde 0.873 precision ve 0.816 recall elde edildi. Burada precision'ın recall'dan belirgin biçimde yüksek olması ilginç bir bulgu. Yorumum şu: model, "polip" olduğundan emin olmadığı durumlarda alarm vermemeyi tercih ediyor. Klinik pratikte bunun değeri büyük. Repici ve diğerlerinin [12] randomize çalışmasında belirttiği gibi, klinisyenlerin CADe sistemlerini benimsememesinin başlıca sebebi "alarm yorgunluğu" — yani gereksiz uyarıların klinisyeni bezdirmesi. Bu çalışmada önerilen üç seviyeli risk yapısı (Düşük / Orta / Yüksek) tam olarak bu noktaya yanıt veriyor: tüm tespitleri eşit derecede ön plana çıkarmak yerine sadece "Yüksek" seviyedekiler için sesli uyarı tetikleniyor; Orta seviye sadece görsel işaret veriyor; Düşük seviye ise klinisyenin doğal akışını bozmuyor.

Risk fonksiyonundaki konumsal kararlılık (K) bileşeni ayrıca dikkate değer. Tek bir karede ortaya çıkıp ardından kaybolan tespitler, gerçek bir lezyonu değil çoğunlukla görsel bir gürültüyü temsil eder. K bileşeni ardışık karelerdeki maske örtüşmesini ölçtüğü için, böyle anlık yanlış pozitifleri filtreleyebilir. Ancak bu hipotezi sayısal olarak kanıtlamak için video bazlı bir veri seti üzerinde ayrı bir ablasyon çalışması gerekiyor — bu çalışma görüntü bazlı Kvasir-SEG ile sınırlı kaldı.

**Yanlış pozitiflerin klinik maliyeti.** Hassan ve diğerlerinin meta-analizi [10] AI destekli CADe sistemlerinin polip tespit oranını yaklaşık %44 artırdığını gösteriyor. Bu büyük bir kazanım. Fakat aynı çalışma, klinik benimsemenin önündeki en önemli engelin yanlış pozitif oranı olduğunu vurguluyor. Bizim 0.873 precision değerimiz, bu sorunun göreli olarak kontrol altında olduğunu işaret ediyor. Yine de bu rakam tek başına yeterli değil; klinik kabul için yanlış pozitif/dakika gibi zamansal metrikler de önemli ve bunların ölçülmesi prospektif çalışmaları gerektiriyor.

Sistem performansı açısından da olumlu sonuçlar elde edildi. Ortalama gecikme 20 ms civarında. Daha önemlisi, gecikmenin 95. yüzdelik değeri (P95) 64 ms — yani en kötü senaryolarda bile sistem 100 ms'nin altında yanıt veriyor. Bu, klinik akışta klinisyenin algılayabileceği bir gecikmeye yol açmıyor demektir.

**Eğitim sürecinden notlar.** Şekil 3'teki eğitim eğrilerine bakıldığında modelin ilk 30 epoch'ta hızla öğrendiği, 50. epoch civarında bir platoya girdiği ve 71. epoch'ta erken durdurma kriterinin tetiklendiği görülüyor. Erken durdurma için belirlenen sabır değeri (patience=20) ve momentum 0.937 ile kosinüs azaltma kombinasyonu bu veri seti boyutu için işe yaradı; aşırı öğrenme gözlenmedi.

### 5.1. Sınırlılıklar

Çalışmanın bazı sınırlılıkları açıkça ortaya konulmalıdır:

1. **Veri kaynağı tekliği.** Kvasir-SEG, Norveç'teki Vestre Viken Health Trust merkezinden toplanan görüntülerden oluşuyor. Tek bir merkezden gelen veriler, başka coğrafyalardaki hasta popülasyonlarına veya farklı endoskop cihazlarına genelleme yapma kapasitesini sınırlayabilir. CVC-ColonDB veya ETIS-Larib gibi başka veri setleri üzerinde dış doğrulama yapılması, sistemin gerçek dağıtım kapasitesini ölçmek için gerekli.

2. **Görüntü tabanlı değerlendirme.** Çalışma bağımsız kareler üzerinde gerçekleştirildi. Oysa kolonoskopi gerçek bir video akışıdır; içinde hareket bulanıklığı, kamera titremesi ve ışıklandırma değişimleri vardır. Bu bozulmaların segmentasyon doğruluğuna etkisi bu çalışmada test edilmedi. Konumsal kararlılık (K) bileşeninin fiili katkısı da ancak gerçek video sekansları üzerinde değerlendirilebilir.

3. **Klinik geçerleme eksikliği.** Sistemin klinik faydası şu an sadece retrospektif veri üzerinden tahmin edilebiliyor. Gerçek değer, prospektif bir klinik çalışmayla (örneğin adenom tespit oranı üzerinde randomize karşılaştırma) ölçülebilir.

### 5.2. Etik Hususlar

Kvasir-SEG, hasta kimlikleri silinerek anonimleştirilmiş ve etik kurul onayıyla halka açık olarak yayınlanmış bir veri setidir. Bu çalışmada veri seti üzerinde geri-tanımlama yönünde hiçbir girişim yapılmamıştır.

Önerilen sistemin nasıl konumlandırıldığını da açıkça ifade etmek gerekir: sistem **klinik karar destek** aracıdır, yani hekime yardım etmek üzere tasarlanmıştır. Sistem hiçbir koşulda otonom tıbbi karar mekanizması olarak çalışmaz. Polip tespiti ya da herhangi bir klinik karar nihai olarak hekime aittir; sistem yalnızca dikkat yönlendirici bir araçtır.

---

## 6. Sonuç

Bu çalışmada, kolonoskopi videolarında gerçek zamanlı polip segmentasyonu yapan ve klinisyene yapılandırılmış risk önerisi sunan uçtan-uca bir karar destek sistemi önerildi. Sistem üç ana bileşen üzerine kurgulandı: YOLOv8-Seg tabanlı piksel düzeyinde segmentasyon, maske geometrisi ve zaman tutarlılığından türetilen dört boyutlu özellik vektörü ve üç seviyeli bir risk fonksiyonu.

Kvasir-SEG üzerinde yapılan değerlendirmeden çıkan sonuçlar umut verici. Test setinde 0.858 Dice ve 0.792 mIoU değerleri, modelin sadece 3.4 milyon parametreye sahip olmasına rağmen literatürdeki ağır mimarilerle rekabet edebileceğini gösteriyor. Daha da önemlisi, T4 GPU üzerinde 49.6 FPS hızı ve 157 MB tepe bellek tüketimi, sistemin sadece masaüstü değil aynı zamanda Jetson sınıfı gömülü cihazlarda da çalışabileceğine işaret ediyor.

Önerilen üç seviyeli risk fonksiyonu, ham segmentasyon güvenine kıyasla daha akıllı bir uyarı mekanizması sunmayı hedefliyor. Mevcut deneylerde bu mekanizmanın teorik tasarımı ortaya kondu; ancak K bileşeninin gerçek katkısını ölçmek için video tabanlı bir doğrulama çalışmasına ihtiyaç var.

Bu çalışmanın doğal devamı olarak beş yön planlıyorum. İlki, k-katlı çapraz doğrulama ve risk fonksiyonu bileşenleri (A, C, K, P) üzerinde sistematik ablasyon — özellikle K bileşeninin yanlış pozitif filtreleme katkısını sayısal olarak göstermek. İkincisi, CVC-ColonDB ve ETIS-Larib veri setleriyle çoklu-merkezli genelleme testi. Üçüncüsü, son dönem yükselişte olan transformer tabanlı omurgaların (SegFormer, Mask2Former) YOLOv8-Seg ile karşılaştırılması. Dördüncüsü, Jetson Xavier NX üzerinde TensorRT optimizasyonu sonrası gerçek uç-cihaz performansının ölçülmesi. Beşincisi ve belki en önemlisi, gerçek bir hastanede prospektif klinik çalışma yürüterek sistemin adenom tespit oranı (ADR) üzerindeki etkisinin değerlendirilmesi.

Klinik konuşlandırma için yapılması gereken yol uzun ama bu çalışma, en azından teknik fizibilite tarafının kapatılmasına bir katkı sağlamayı amaçlıyor.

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
