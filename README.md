# Kolonoskopi Videolarında YOLOv8-Seg Tabanlı Gerçek Zamanlı Polip Segmentasyonu ve Klinik Karar Destek Sistemi

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8--Seg-yellow.svg)
![Dataset](https://img.shields.io/badge/Dataset-Kvasir--SEG-green.svg)
![Status](https://img.shields.io/badge/Status-Akademik%20%C3%96dev-success.svg)

Bu depo, **Beykoz Üniversitesi Yazılım Mühendisliği** bölümünde verilen "Video Segmentasyonu ve Karar Destek Sistemi" ödevi için hazırlanmıştır. Çalışmanın hedefi, kolonoskopi videolarında gerçek zamanlı polip segmentasyonu yaparak segmentasyon çıktısı üzerinden klinisyene yapılandırılmış risk seviyesi öneren bütünleşik bir karar destek sistemidir.

> **Yazar:** Mohammadhossein Jahanbani — Öğrenci No: 2504040166 — ✉️ jahanbanilmu@gmail.com

---

## 🎯 Özet

| Bileşen | Detay |
|---|---|
| **Veri seti** | Kvasir-SEG (1.000 kolonoskopi görüntüsü + uzman maskeleri) |
| **Mimari** | Ultralytics YOLOv8n-Seg (3.4 M parametre) |
| **Eğitim** | NVIDIA T4 GPU, 71 epoch (erken durdurma), SGD + kosinüs LR |
| **Karar destek** | 4 öznitelik (A,C,K,P) → 3 seviyeli risk (Düşük / Orta / Yüksek) |
| **Çıktı** | Gerçek zamanlı maske + risk uyarısı + klinisyen overlay |

## 📊 Sonuçlar

### Segmentasyon performansı (Kvasir-SEG test seti, n=100)

| Metrik | Bu Çalışma | PraNet [Fan 2020] | U-Net |
|---|---|---|---|
| **Dice** | **0.858 ± 0.207** | 0.898 | 0.818 |
| **mIoU** | **0.792 ± 0.227** | 0.840 | — |
| **mAP@0.5 (seg)** | **0.876** | 0.879 | — |
| **Parametre** | **3.4 M** | 32.5 M | 31.0 M |
| **FPS** | **49.6** | ~30 | ~25 |

> ✨ **Çıkarım:** PraNet'ten %4 daha düşük Dice, **10 kat daha az parametre** ve **%65 daha yüksek FPS**. Klinik konuşlandırma için daha iyi denge.

### Sistem performansı

| Metrik | Değer |
|---|---|
| FPS (T4 GPU, 640×640, batch=1) | **49.58** |
| Ortalama gecikme | 20.2 ms |
| P95 gecikme | 64.1 ms |
| GPU tepe bellek | 157 MB |

## 🖼️ Görsel Sonuçlar

### Niteliksel segmentasyon karşılaştırması
![Qualitative grid](gorseller/qualitative_grid.png)
*Test setinden seçilmiş 4 örnek için: (sol) orijinal, (orta) YOLOv8-Seg tahmini, (sağ) ground truth.*

### Eğitim eğrileri
![Training curves](gorseller/training_curves.png)
*Eğitim/doğrulama kayıpları ve Precision/Recall/mAP eğrileri (71 epoch, erken durdurma).*

### Karışıklık matrisi & PR eğrisi
| | |
|---|---|
| ![Confusion matrix](gorseller/confusion_matrix.png) | ![PR curve](gorseller/mask_pr_curve.png) |

## 🏗️ Sistem Mimarisi

```
Video → Ön İşleme → YOLOv8-Seg → Özellik Çıkarımı (A,C,K,P) → Risk Skoru → Klinisyen Uyarısı
```

Bileşenler:

1. **Ön İşleme** — 640×640 letterbox, ImageNet normalizasyonu, augmentation
2. **Segmentasyon** — CSPDarknet backbone + PAN-FPN neck + anchor-free head + maske prototipleri
3. **Özellik Çıkarımı** — Normalleştirilmiş alan (A), güven (C), zamansal kararlılık (K), sınır pürüzlülüğü (P)
4. **Karar Destek** — `R = 0.45·C + 0.25·A + 0.20·K + 0.10·P` → {Düşük: R<0.40, Orta: 0.40≤R<0.70, Yüksek: R≥0.70}
5. **EMA Yumuşatma** — Son 10 karenin α=0.6 EMA'sı (alarm flickering önler)

Detaylı diyagram ve denklemler için makaleye bakınız: [`makale.pdf`](makale.pdf)

## 📁 Depo Yapısı

```
.
├── makale.md / .pdf / .docx       # 21 sayfalık IMRaD akademik makale (Türkçe, IEEE atıf)
├── kod/                            # Çalıştırılabilir Python kodları
│   ├── preprocess.py               #   Kvasir-SEG → YOLO format dönüşümü
│   ├── train.py                    #   YOLOv8n-Seg eğitim scripti
│   ├── decision_support.py         #   A,C,K,P özellik çıkarımı + risk skorlama
│   ├── inference.py                #   Video/görüntü pipeline + risk overlay
│   ├── evaluate.py                 #   mAP/mIoU/Dice/FPS hesaplama
│   └── requirements.txt
├── kvasir_yolov8seg.ipynb         # Google Colab eğitim notebook'u (T4 GPU)
├── gorseller/                      # Makaledeki tüm şekiller
├── results/                        # Eğitim çıktıları
│   ├── best.pt                     #   Eğitilmiş YOLOv8n-Seg ağırlığı
│   ├── training_log.csv            #   Epoch-by-epoch metrikler
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── eval_report/
│       ├── paper_tables.csv        #   Makale tabloları için ham değerler
│       ├── eval_report.json
│       ├── qualitative_grid.png
│       └── ultralytics_val/        #   Ultralytics val çıktıları
└── data/README.md                  # Kvasir-SEG indirme talimatı
```

## 🚀 Hızlı Başlangıç

### Seçenek 1: Eğitilmiş modeli kullan (en kolay)

```bash
git clone https://github.com/jahanj/kolonoskopi-yolov8seg.git
cd kolonoskopi-yolov8seg/kod
pip install -r requirements.txt

# Test görüntüsü/videosu üzerinde inferans
python inference.py \
    --weights ../results/best.pt \
    --source  path/to/video.mp4 \
    --out     ../results/demo
```

### Seçenek 2: Sıfırdan eğit

**Google Colab (önerilen — ücretsiz T4 GPU, ~45 dk):**

1. [`kvasir_yolov8seg.ipynb`](kvasir_yolov8seg.ipynb) dosyasını [Colab](https://colab.research.google.com)'a yükleyin
2. **Runtime → Change runtime type → T4 GPU**
3. **Runtime → Run all**
4. Pipeline otomatik olarak: Kvasir-SEG'i indirir → YOLO formatına çevirir → eğitir → değerlendirir → `results_package.zip` üretir

**Lokal (CUDA GPU gerektirir):**

```bash
cd kod
python preprocess.py --src ../data/Kvasir-SEG --dst ../data/kvasir_yolo
python train.py --data ../data/kvasir_yolo/dataset.yaml --epochs 100 --batch 16
python evaluate.py --weights ../results/best.pt --data ../data/kvasir_yolo/dataset.yaml
```

## 🔄 Tekrarlanabilirlik

- `seed=42` tüm rastgele bileşenler için sabit (`train.py`, `preprocess.py`, notebook)
- PyTorch deterministik mod etkin (`torch.backends.cudnn.deterministic=True`)
- Hiperparametreler makale Tablo 2 ile birebir uyumlu, kodda açıkça yazılı

## 📚 Veri Seti Atıfı

```bibtex
@inproceedings{jha2020kvasir,
  title={Kvasir-SEG: A Segmented Polyp Dataset},
  author={Jha, Debesh and Smedsrud, Pia H. and Riegler, Michael A. and
          Halvorsen, Pål and de Lange, Thomas and Johansen, Dag and
          Johansen, Håvard D.},
  booktitle={MultiMedia Modeling (MMM)},
  pages={451--462},
  year={2020},
  publisher={Springer}
}
```

İndirme: https://datasets.simula.no/kvasir-seg/

## 📖 Anahtar Kaynaklar

Makaledeki tam atıf listesi (18 kaynak, IEEE stili) için [`makale.md`](makale.md#kaynakça) bölümüne bakınız.

- **U-Net** — Ronneberger et al. (MICCAI 2015)
- **PraNet** — Fan et al. (MICCAI 2020) — polip segmentasyonu SOTA
- **Kvasir-SEG** — Jha et al. (MMM 2020) — veri seti
- **YOLOv8** — Jocher et al. (Ultralytics 2023)
- **CADe klinik faydası** — Wang et al. (Gut 2019), Repici et al. (Gastroenterology 2020)
- **Meta-analiz** — Hassan et al. (Gastrointest Endosc 2021)

## ⚖️ Akademik & Etik Hususlar

- **Veri etiği:** Kvasir-SEG, etik kurul onaylı ve anonimleştirilmiş bir açık veri setidir; bu çalışmada geri-tanımlama girişimi yapılmamıştır.
- **Klinik konumlandırma:** Sistem **klinik karar destek aracıdır**; otonom tıbbi karar mekanizması değildir. Nihai klinik karar hekime aittir.
- **Lisans:** Kod akademik kullanım için açıktır. Veri seti kendi lisansına tabidir (Kvasir-SEG: CC BY-NC 4.0).

## 📝 Atıf

Bu çalışmayı kullanırsanız:

```
Jahanbani, M. (2026). Kolonoskopi Videolarında YOLOv8-Seg Tabanlı Gerçek Zamanlı
Polip Segmentasyonu ve Klinik Karar Destek Sistemi. Beykoz Üniversitesi,
Yazılım Mühendisliği. https://github.com/jahanj/kolonoskopi-yolov8seg
```

---

*Beykoz Üniversitesi — Video Segmentasyonu ve Karar Destek Sistemi Ödevi — Mayıs 2026*
