# Liquid NN (CfC/LTC) + Hardware τ Emulator (Quantization + Drift)

This is a **minimal, runnable scaffold** to experiment with Liquid/Continuous-time neural cells (CfC-style closed form and LTC-style ODE)
augmented with a **hardware-leaning time-constant model**: quantized \(1/τ\) (conductance-like), programming noise, and slow drift.
It also includes starter training scripts for a **synthetic NeuroMorse** temporal dataset and a **DVS128 Gesture** loader (via `tonic`).

> ✅ Focus: show end-to-end loops with τ-quantization & drift, write-cost regularization, and quick ablations.

## Environment

```bash
python -m venv .venv && source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If you want to run DVS128 Gesture experiments:
```bash
pip install tonic==1.5.0  # if not in requirements
```

> If `tonic` or the dataset download is unavailable, you can still run **NeuroMorse** end-to-end.

## Project Layout

```
lnn_memristor/
  datasets/
    neuro_morse.py         # synthetic Morse-like temporal classification dataset
    dvs_gesture.py         # DVS128 Gesture frames loader (requires `tonic`)
  lnn_hw/
    hardware.py            # τ quantization + drift + write-cost regularizer (HardwareTauEmulator)
    cells.py               # CfC cell (closed-form) and LTC cell (RK4 ODE)
    models.py              # Small models combining encoders + cells + classifier
    utils.py               # Training/eval loops and helpers
  train_neuro_morse.py     # quick-start training script on NeuroMorse
  train_dvs_gesture.py     # starter script for DVS128 Gesture (with tiny CNN encoder)
  ablations.py             # grid over {levels, drift_ppm, noise_std} etc. -> CSV
  requirements.txt
  README.md
```

## Quickstart (NeuroMorse)

```bash
python train_neuro_morse.py --model cfc --epochs 5 --levels 16 --hidden 128
# Try LTC, different τ configs:
python train_neuro_morse.py --model ltc --epochs 5 --levels 8 --drift-ppm 25 --noise-std 0.02
```

Expected quick sanity (CPU, few epochs): accuracy rises above random with stable training.
Increase `--epochs`, `--samples` for better performance.

## DVS128 Gesture (starter)

```bash
# Requires `tonic` and dataset download (done automatically by tonic)
python train_dvs_gesture.py --model cfc --epochs 5 --frames 20 --downsample 0.25 --hidden 256
```

**Note:** The provided transform uses a frame-slicing approach; feel free to replace with your preferred event-to-frame pipeline.
If the exact `tonic.transforms.ToFrame` signature differs in your environment, adjust the arguments in `datasets/dvs_gesture.py` (it is clearly marked).

## Ablations

```bash
python ablations.py --grid-levels 4,8,16 --grid-drift 0,25,100 --grid-noise 0.0,0.02 --model cfc --epochs 3
# results saved to ablations_results.csv
```

## Key Design Points

- **Correct mapping:** we model \(1/τ\) (not \(τ\)) as a **positive conductance-like** quantity. The closed-form update uses:
  \[ h_{t+Δt} = e^{-Δt·(1/τ)} h_t + ig(1 - e^{-Δt·(1/τ)}ig) · u(x_t, h_t) \]
  where \(u\) is a learned steady-state target.
- **Hardware emulator:** `HardwareTauEmulator` applies:
  - **Log-space quantization** to a fixed number of levels (e.g., 8/16/32).
  - **Programming noise** (multiplicative).
  - **Slow drift** (ppm/s) accumulated over wall-clock Δt.
  - A **write-cost** metric that penalizes commanded changes to the quantized \(1/τ\).
- **LTC vs CfC:** LTC cell integrates an ODE with RK4; CfC uses the closed-form update above.

## Where to plug real hardware later

- Replace `HardwareTauEmulator` with your driver (program/verify, calibration; still return effective \(1/τ\)).
- Use the write-cost API to reflect endurance-aware training.

---

MIT License (scaffold only).
