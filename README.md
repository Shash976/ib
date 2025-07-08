# IB Coursework Repository

This repository contains all major code, data, and analysis for my International Baccalaureate (IB) coursework, split into two main parts:
- **Computer Science Extended Essay (EE)** — contained in the `ee` directory
- **Mathematics: Analysis & Approaches Internal Assessment (Math AA IA)** — contained in the `math_ia` directory

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [ee (Computer Science Extended Essay)](#ee-computer-science-extended-essay)
  - [Overview](#ee-overview)
  - [Key Files](#ee-key-files)
  - [Usage Notes](#ee-usage-notes)
- [math_ia (Math AA Internal Assessment)](#math_ia-math-aa-internal-assessment)
  - [Overview](#math_ia-overview)
  - [Key Files](#math_ia-key-files)
  - [Usage Notes](#math_ia-usage-notes)
- [Requirements](#requirements)
- [License](#license)

---

## Repository Structure

```
ib/
├── ee/           # Computer Science EE code, experiments, notes, and scripts
├── math_ia/      # Math IA code, analysis scripts, and data processing
└── README.md     # This file
```

---

## ee (Computer Science Extended Essay)

### ee Overview

The `ee` folder contains code, Jupyter notebooks, and other resources used in my Computer Science Extended Essay for the IB Diploma Programme. The main focus of the EE is on **facial recognition algorithms and bias**, comparing model performance across demographic groups using machine learning tools.

Key themes:
- Face recognition using deep learning (FaceNet, DeepFace, InsightFace)
- Dataset analysis (LFW, BFW)
- Evaluation of algorithmic bias across race and gender
- Python-based experiments and benchmarking

### ee Key Files

- `notes.ipynb` — Main Jupyter notebook for experiments, data analysis, and result visualizations. Includes:
  - Data loading and preprocessing routines
  - Use of FaceNet and DeepFace models for embedding extraction and evaluation
  - ROC AUC and time benchmarking
  - Error logs and troubleshooting sections
- `funcs.py` — Helper functions for dataset manipulation, experiment routines, and evaluation. Contains:
  - Dataset directory references and sample selection logic
  - Functions for running and comparing models on different demographic subgroups
- `model_load.ipynb` — Notebook for testing model loading (PyTorch, TensorFlow, Keras)
- `trial3.ipynb` — Additional experiments and data processing, including sector-wise analysis and alternative model tests
- `ift/share/man/man1/ttx.1` — Documentation/manpage (possibly unrelated, included as a file in the repo)
- Other data or experiment files relevant to EE

### ee Usage Notes

- The code uses Python 3 and requires libraries such as `tensorflow`, `keras`, `deepface`, `opencv-python`, `matplotlib`, and `scikit-learn`.
- Some scripts reference local dataset paths (see `funcs.py` and `notes.ipynb`). Update these paths to point to your datasets if re-running experiments.
- Evaluation focuses on facial recognition accuracy and fairness metrics.

---

## math_ia (Math AA Internal Assessment)

### math_ia Overview

The `math_ia` folder contains all code, data processing, and analysis for my IB Mathematics: Analysis & Approaches Internal Assessment. The IA investigates **the impact of U.S. presidential elections on stock market sectors** using mathematical modeling and statistical analysis.

Key themes:
- Stock market data extraction and normalization
- Analysis of sector-wise and overall market changes around major elections (2016, 2020, 2024)
- Calculation of first and second derivatives (rates of change and acceleration)
- Integration of time series for cumulative impact
- Visualization of sector impacts via graphs and heatmaps

### math_ia Key Files

- `data_extract.py` — Extracts and aligns stock price data for each company around election dates. Computes price and percentage changes, saving results to CSV.
- `data_analysis.py` — Loads processed data and computes cumulative returns, rates of change, and compares across election years.
- `data_math.py` — Contains sector classification, mathematical computations for acceleration (second derivative), cumulative impact (integration), and sector-wise analysis routines.
- `data_graphs.py` — Produces line graphs, bar charts, scatter plots, and heatmaps illustrating market reactions and sector-wise impacts.
- `data_multi_graphs.py` — Advanced visualizations, including heatmaps of first derivatives and before/after election bar graphs for sectors.
- `integrate_stocks.py` — Numerically integrates sector-wise changes before and after elections and generates comparative bar plots.
- `derivate_stocks.py` — Computes and visualizes sector-wise first derivatives; saves trends and results.
- **Data Files:** CSVs for each election year with processed stock prices and changes.

### math_ia Usage Notes

- Scripts are in Python 3 and require `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scipy`.
- Some scripts reference specific data paths (e.g., inside OneDrive). Update these to your local copies as needed.
- All mathematical and statistical calculations are explained in code comments.

---

## Requirements

- Python 3.8+
- Recommended: Virtual environment (venv or conda)
- Install required packages with:
  ```bash
  pip install -r requirements.txt
  ```
- For Jupyter notebooks:
  ```bash
  pip install notebook
  ```

> **Note:** There is currently no `requirements.txt` in the repo. Install packages as needed based on import errors.

---

## License

This repository is intended for educational purposes only. If you wish to use or adapt the code, please credit the author.

---
