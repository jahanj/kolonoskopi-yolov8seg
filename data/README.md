# Veri Dizini

Bu dizin veri seti için ayrılmıştır. Veri dosyaları `.gitignore` ile depo dışında bırakılmıştır.

## Kvasir-SEG İndirme

```bash
wget https://datasets.simula.no/downloads/kvasir-seg.zip
unzip kvasir-seg.zip -d Kvasir-SEG
```

Beklenen yapı:

```
data/
├── Kvasir-SEG/
│   ├── images/    (1000 .jpg)
│   └── masks/     (1000 .jpg)
└── README.md       (bu dosya)
```

Ardından `kod/preprocess.py` çalıştırılarak `data/kvasir_yolo/` üretilir.

## Alternatif Kaynak

- Resmi sayfa: https://datasets.simula.no/kvasir-seg/
- Atıf: Jha et al. (2020), MMM Conference.
