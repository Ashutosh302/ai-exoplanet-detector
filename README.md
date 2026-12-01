# 🪐 AI Exoplanet Transit Detector

An end-to-end Python and PyTorch pipeline with an interactive **Streamlit** web application for detecting and classifying exoplanet transit candidates from **NASA TESS** light curves using Box Least Squares (BLS) periodograms, analytical transit fitting, and a 1D Convolutional Neural Network (`ExoplanetCNN1D`).

---

## ✨ Features

- **NASA MAST Integration (`src/download.py`)**: Automatically queries and caches 2-minute cadence TESS SPOC light curves (with `TESS-SPOC` and `QLP` fallbacks) via `lightkurve`.
- **Light Curve Preprocessing (`src/preprocess.py`)**:
  - NaN removal and upper-only sigma clipping (preserving downward transit dips).
  - Flux normalization and Savitzky-Golay detrending (`lightkurve.flatten`).
  - Box Least Squares (`astropy.timeseries.BoxLeastSquares`) periodogram search.
  - Phase folding and uniform 500-bin 1D vectorization for neural network inference.
- **Deep Learning Classifier (`src/classifier.py`)**: PyTorch 1D-CNN (`ExoplanetCNN1D`) trained to classify phase-folded light curves into three categories:
  1. `Exoplanet Candidate`
  2. `Eclipsing Binary`
  3. `Noise / False Positive`
- **Analytical Parameter Fitting & SNR (`src/fit_parameters.py`)**: Non-linear `scipy.optimize.curve_fit` box-transit model to estimate transit depth, duration, uncertainties, and Signal-to-Noise Ratio (SNR).
- **Interactive Streamlit Dashboard (`app.py`)**: Includes curated preset stars, custom TIC ID lookup, physics-based sanity checks, detrended and phase-folded plots, confidence breakdowns, and astrophysical explanations.
- **Batch Processing Pipeline (`run_pipeline.py`)**: Evaluates multiple TIC IDs or targets from an xCTL CSV catalog and exports results to `detection_report.csv` and `./outputs/`.

---

## 📁 Project Structure

```text
ai-exoplanet-detector/
├── app.py                  # Interactive Streamlit web application
├── run_pipeline.py         # Batch processing script & CSV report generator
├── trainmode.py            # Synthetic dataset generator & 1D-CNN training script
├── requirements.txt        # Core Python dependencies
├── models/
│   └── exoplanet_cnn.pth   # Pre-trained PyTorch 1D-CNN weights
├── exoplanet_cnn.pth       # Copy of pre-trained weights
└── src/
    ├── download.py         # TESS light curve fetching & local FITS caching
    ├── preprocess.py       # Cleaning, detrending, BLS search, and phase binning
    ├── classifier.py       # ExoplanetCNN1D architecture & inference helper
    └── fit_parameters.py   # Box-transit curve fitting & SNR calculation
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Ashutosh302/ai-exoplanet-detector.git
cd ai-exoplanet-detector
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
pip install streamlit tqdm
```

> **Note:** `streamlit` (used by `app.py`) and `tqdm` (used by `run_pipeline.py`) are required in addition to the packages listed in `requirements.txt`.

### 3. Run the Streamlit Web App

```bash
python -m streamlit run app.py
```

Open the local URL shown in your terminal (typically `http://localhost:8501`). You can test built-in presets such as:
- **HD 202772 A b** (`TIC 286923464`) — Exoplanet Candidate
- **YY CrB** (`TIC 29287800`) — Eclipsing Binary
- **Proxima Centauri** (`TIC 388857263`) — Noise / False Positive
- Or enter any **Custom TIC ID** with TESS SPOC/QLP light curve data.

### 4. Run the Batch Pipeline

```bash
python run_pipeline.py
```

This runs the benchmark target list (`TIC 25155310`, `TIC 149603524`, `TIC 307210830`, `TIC 272074677`), saves diagnostic plots to `./outputs/`, and writes a summary table to `detection_report.csv`.

### 5. Retrain the Model (Optional)

```bash
python trainmode.py
```

Generates a synthetic 3-class dataset (1,200 samples per class, 500 phase bins) and trains `ExoplanetCNN1D` for 15 epochs, saving weights to `./models/exoplanet_cnn.pth`.

---

## 🧠 Model & Scientific Notes

- **Architecture**: `ExoplanetCNN1D` consists of 3 `Conv1d -> BatchNorm1d -> ReLU -> MaxPool1d` blocks (16 → 32 → 64 channels) followed by Dropout and a 2-layer MLP head (`128 -> 3`).
- **Training Data**: In `trainmode.py`, the model is trained on **synthetic light curves** (flat-bottomed boxcars for exoplanets, V-shaped primary + secondary dips for eclipsing binaries, and sinusoidal + Gaussian noise for false positives) rather than labeled NASA Exoplanet Archive ground-truth light curves.
- **Physics Overrides (`app.py`)**: To guard against sim-to-real domain shift on real TESS observations, the Streamlit app applies heuristic sanity checks on fitted transit depth and BLS peak power before displaying the final verdict.

---

## 🛠️ Tech Stack

- **Data & Astronomy**: `lightkurve`, `astropy`, `scipy`, `numpy`, `pandas`
- **Deep Learning**: `torch`, `torchvision`, `scikit-learn`
- **Visualization & UI**: `matplotlib`, `streamlit`
