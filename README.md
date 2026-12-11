# HistoFusion-Net
Research prototype for magnification-conditioned CNN–Swin fusion in breast histopathology. **Not trained or experimentally validated. No reported manuscript targets are reproduced or guaranteed.**

## Data
- BreakHis: https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/
- BACH: https://iciar2018-challenge.grand-challenge.org/Dataset/
Download separately under their terms. Preserve BreakHis filenames. For BACH arrange 100 images each in Benign, InSitu, Invasive; exclude Normal. External evaluation assumes 200x and averages five fold models.

## Run
```bash
pip install -r requirements.txt
python train.py --data /path/to/BreakHis --classes 2
python train.py --data /path/to/BreakHis --classes 8
python external_validation.py --data /path/to/BACH
python complexity.py
python gradcam.py --image IMAGE.png --checkpoint runs/2_full/fold0.pt --reference runs/2_full/ref0.png --mag 200
```
For ablation repeat training with `--mode cnn`, `swin`, `fixed`, `adaptive`, `full` for both class counts. Use `--batch 8` if GPU memory is insufficient and disclose the change. Results and out-of-fold predictions are saved under runs/. Benchmark other architectures separately under the same protocol. No benchmark values are embedded.

## Implementation decisions
16-dimensional magnification embedding; fixed fusion is equal averaging; inner grouped validation for early stopping on macro F1; training-only stain reference is the first training image. Macenko implementation is a prototype and falls back to original image on estimation failure. Verify patient identifiers, stain normalization, class counts and dataset labels before full runs. FLOP estimates may omit unsupported operators. Dependencies are not fully pinned; record actual versions and hardware. This code has only been syntax checked, not runtime tested. Do not claim clinical validation.
