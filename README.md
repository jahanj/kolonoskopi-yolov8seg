# Kolonoskopi Videolarında YOLOv8-Seg Tabanlı Gerçek Zamanlı Polip Segmentasyonu ve Klinik Karar Destek Sistemi

Bu depo, Beykoz Üniversitesi Yazılım Mühendisliği bölümünde verilen "Video Segmentasyonu ve Karar Destek Sistemi" ödevi için hazırlanmıştır.

**Yazar:** Mohammadhossein Jahanbani (Öğrenci No: 2504040166) — jahanbanilmu@gmail.com

> **Akademik notu:** Bu depo bir başlangıç şablonu / referans uygulama olarak hazırlanmıştır. Makale Bulgular bölümündeki tablolarda boş bırakılan `[____]` alanları **öğrencinin kendi koşturduğu deney sonuçlarıyla** doldurulmalıdır. Aşağıdaki "Tekrar üretme adımları" bölümünü takip ederek gerçek sayıları üretebilirsiniz.

## İçindekiler

- `makale.md` — Türkçe akademik makale (IMRaD, IEEE atıf)
- `kod/preprocess.py` — Kvasir-SEG → YOLOv8-Seg formatı dönüşümü
- `kod/train.py` — YOLOv8n-Seg eğitimi
- `kod/decision_support.py` — Karar destek modülü (özellik çıkarımı + risk skorlama)
- `kod/inference.py` — Video/görüntü üzerinde uçtan-uca çıkarım + risk uyarısı
- `kod/evaluate.py` — Segmentasyon ve sistem metriklerinin hesaplanması
- `kod/requirements.txt` — Python bağımlılıkları
- `data/` — Veri seti yer tutucu (Kvasir-SEG indirin)
- `results/` — Eğitim/değerlendirme çıktıları (deneylerden sonra dolacaktır)
- `gorseller/` — Makale için üretilen şekiller

## Sistem Mimarisi

```
Video → Ön İşleme → YOLOv8-Seg → Özellik Çıkarımı (A,C,K,P) → Risk Skoru → Klinisyen Uyarısı
```

Detaylı diyagram için makale Şekil 1'e bakınız.

## Tekrar Üretme Adımları

### 1. Ortam kurulumu

```bash
cd kod
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Veri setini indirme

Kvasir-SEG, Simula Research Laboratory tarafından halka açık olarak yayınlanmıştır:

```bash
mkdir -p ../data
cd ../data
wget https://datasets.simula.no/downloads/kvasir-seg.zip
unzip kvasir-seg.zip -d Kvasir-SEG
```

Sonuçta `data/Kvasir-SEG/{images,masks}/` yapısına sahip olmalısınız.

### 3. YOLO formatına dönüştürme

```bash
python preprocess.py --src ../data/Kvasir-SEG --dst ../data/kvasir_yolo
```

Bu komut, stratifiye 80/10/10 bölmesini oluşturur ve `data/kvasir_yolo/dataset.yaml` üretir.

### 4. Eğitim

```bash
python train.py --data ../data/kvasir_yolo/dataset.yaml --epochs 100 --batch 16 --device 0
```

Sonuç dizini: `results/yolov8n_seg_kvasir/` (en iyi ağırlık `weights/best.pt`).

### 5. Değerlendirme (makale tabloları için)

```bash
python evaluate.py \
    --weights ../results/yolov8n_seg_kvasir/weights/best.pt \
    --data    ../data/kvasir_yolo/dataset.yaml \
    --out     ../results/eval_report
```

Üretilen dosyalar:
- `results/eval_report/eval_report.json` — Tüm metrikler.
- `results/eval_report/paper_tables.csv` — Tablo 4 ve Tablo 6'ya doğrudan yapıştırılabilir değerler.
- `results/eval_report/ultralytics_val/*.png` — Confusion matrix, PR curve, vb.

### 6. Çıkarım demosu

Video üzerinde:
```bash
python inference.py \
    --weights ../results/yolov8n_seg_kvasir/weights/best.pt \
    --source  ../data/sample.mp4 \
    --out     ../results/inference_demo
```

Görüntü klasörü üzerinde (örneğin test seti):
```bash
python inference.py \
    --weights ../results/yolov8n_seg_kvasir/weights/best.pt \
    --source  ../data/kvasir_yolo/images/test \
    --out     ../results/inference_demo \
    --image-mode
```

### 7. Makale tablolarını güncelleme

`results/eval_report/paper_tables.csv` dosyasındaki değerleri `makale.md` içindeki Tablo 4, Tablo 6 ve Tablo 7'deki `[____]` alanlarına yapıştırın.

## Donanım Önerisi

| Bileşen | Asgari | Önerilen |
|---------|--------|----------|
| GPU     | NVIDIA GTX 1660 (6 GB) | NVIDIA RTX 3060 (12 GB) |
| RAM     | 8 GB    | 16 GB     |
| Depo    | 5 GB    | 20 GB     |
| Python  | 3.9+    | 3.10+     |

## Tekrarlanabilirlik

- `seed=42` tüm rastgele bileşenler için sabitlenmiştir (`train.py`, `preprocess.py`).
- PyTorch deterministik mod etkindir.
- Hiperparametreler `train.py` içinde açıkça yazılıdır ve makale Tablo 2 ile birebir uyumludur.

## Veri Seti Atıfı

```
Jha, D., Smedsrud, P. H., Riegler, M. A., Halvorsen, P., de Lange, T., Johansen, D., & Johansen, H. D. (2020).
Kvasir-SEG: A Segmented Polyp Dataset. In MultiMedia Modeling (MMM), Springer, pp. 451-462.
```

## Lisans

- Kod: MIT License
- Veri seti: Kvasir-SEG kendi lisansına tabidir (CC BY-NC 4.0).
- Makale: Akademik kullanım için.

## Atıf

Bu çalışmayı kullanırsanız, lütfen `makale.md` içindeki yazar bilgileriyle atıfta bulunun.
