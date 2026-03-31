### Oxide Coating Uniformity Pipeline

This repository contains a small pipeline to:

- preprocess microscope scan images (perspective correction + cropping)
- compute coating coverage & uniformity heatmaps from masks

For full Chinese documentation, see `docs/README_zh.md`.

#### Quick start

```bash
cd /Users/fengxiaolong/Downloads/迭代数据/氧化物

# 1) install dependencies
pip install -r requirements.txt

# 2) preprocess images for batch 1 (ori -> cropped/warped)
python3 scripts/batch_process.py -i data/氧化物/第1批次

# 3) compute uniformity & export heatmaps + CSV
python3 scripts/batch_metrics.py --batch-root data/氧化物/第1批次
```

