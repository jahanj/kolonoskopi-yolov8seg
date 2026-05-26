# Sonuç Dizini

`train.py`, `evaluate.py` ve `inference.py` çıktılarını içerir. Çalıştırma sonrası beklenen alt dizinler:

```
results/
├── yolov8n_seg_kvasir/         # train.py
│   ├── weights/
│   │   ├── best.pt
│   │   └── last.pt
│   ├── results.png
│   └── confusion_matrix.png
├── eval_report/                # evaluate.py
│   ├── eval_report.json
│   ├── paper_tables.csv
│   └── ultralytics_val/
└── inference_demo/             # inference.py
    ├── annotated.mp4
    ├── risk_log.csv
    └── perf_summary.txt
```

Bu dizin `.gitignore` ile depo dışında tutulmuştur (büyük dosyalar yüzünden). Ödev teslimi için ZIP'leyerek ayrı yükleyebilirsiniz.
