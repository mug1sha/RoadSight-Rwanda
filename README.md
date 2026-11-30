<div align="center">

<img src="screenshots/1.png" alt="RoadSight Rwanda — Landing Page" width="100%">

<br><br>

# RoadSight Rwanda

### Road Accident Risk Analysis &amp; Predictive Intelligence

*Exploring when, where, and why road accidents happen in Rwanda —*  
*transforming accident records into actionable road-safety insights.*

<br>

[![Python](https://img.shields.io/badge/Python-3.14-2d6a4f?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Plotly](https://img.shields.io/badge/Plotly-5.20+-2d6a4f?style=flat-square&logo=plotly&logoColor=white)](https://plotly.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-2d6a4f?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/Dataset-Synthetic-b7950b?style=flat-square)](#data-integrity--limitations)
[![Live Demo](https://img.shields.io/badge/Live_Dashboard-Vercel-1a7f4b?style=flat-square&logo=vercel&logoColor=white)](https://road-sight-rwanda-ebon.vercel.app/dashboard)

<br>

**Group D &nbsp;·&nbsp; Big Data Analytics 2026 &nbsp;·&nbsp; Public Safety &nbsp;·&nbsp; Rwanda 2022–2025**

<br>

---

**[Overview](#overview) &nbsp;·&nbsp; [Key Metrics](#key-metrics) &nbsp;·&nbsp; [Methodology](#methodology) &nbsp;·&nbsp; [EDA](#exploratory-data-analysis) &nbsp;·&nbsp; [Findings](#key-findings) &nbsp;·&nbsp; [ML Model](#machine-learning) &nbsp;·&nbsp; [Dashboard](#interactive-dashboard) &nbsp;·&nbsp; [Stack](#technology-stack) &nbsp;·&nbsp; [Setup](#installation--reproducibility) &nbsp;·&nbsp; [Limitations](#data-integrity--limitations)**

</div>

---

## Overview

RoadSight Rwanda is a Big Data Analytics project that analyses **3,007 cleaned road accident records** across all five Rwandan provinces (2022–2025). The project uncovers temporal, geographic, and risk-factor patterns in the data, trains machine-learning models to classify accident severity, and presents findings through an interactive, self-contained analytics dashboard.

**Central research question:**

> *Can available accident data help us understand the conditions associated with road accident severity, and identify patterns that could support road-safety interventions?*

The project separates two distinct components:

- **Exploratory analysis** — identifying patterns in time, place, vehicles, weather, and road conditions.
- **Predictive modelling** — classifying accident severity (Damage only / Minor / Serious / Fatal) using Random Forest and XGBoost, then honestly reporting performance on a class-imbalanced synthetic dataset.

> **Important:** The dataset is **synthetic and simulated** — created for educational purposes only. It is not official Rwanda National Police or RURA data. All findings are illustrative. See [Data Integrity & Limitations](#data-integrity--limitations).

---

## Key Metrics

<div align="center">

| | | | |
|:---:|:---:|:---:|:---:|
| **3,007** | **5** | **4** | **2022–2025** |
| Accident records | Provinces | Severity classes | Coverage |
| **206 (6.9%)** | **0.320** | **18.0%** | **63.1%** |
| Fatal accidents | RF Macro F1 | Speeding involved | Kigali City share |

</div>

---

## Research Objectives

| # | Objective | Purpose |
|---|---|---|
| 1 | Identify **temporal patterns** | When are accidents most frequent and most severe? |
| 2 | Map **geographic distribution** | Which provinces and districts carry the highest burden? |
| 3 | Investigate **contributing risk factors** | How do speeding, alcohol, lighting, and weather relate to severity? |
| 4 | Analyse **severity distribution** | What proportion of accidents result in injury or death? |
| 5 | Compare **ML classification models** | Can a classifier distinguish severity classes from available features? |
| 6 | Build an **interactive analytics dashboard** | Present all findings in an accessible, shareable interface. |

---

## Methodology

### Pipeline

```mermaid
flowchart LR
    A[Raw Dataset\n3,030 rows · 27 cols] --> B[Data Cleaning\nclean_data.py]
    B --> C[Processed Dataset\n3,007 rows · 35 cols]
    C --> D[EDA & Visualisation\ngenerate_eda.py]
    C --> E[Feature Engineering\n21 ML features]
    E --> F[Train / Test Split\n80 / 20 · stratified]
    F --> G[SMOTE\ntrain set only]
    G --> H[Random Forest\n200 trees · depth 15]
    G --> I[XGBoost\n300 est. · depth 6]
    H --> J[Evaluation\nPrecision · Recall · F1 · Macro F1]
    I --> J
    C --> K[Interactive Dashboard\nbuild_premium_dashboard.py]
    D --> K
    J --> K
```

### Stage notes

| Stage | Detail |
|---|---|
| **Raw data** | 3,030 rows × 27 columns; synthetic accident records |
| **Cleaning** | Dropped 23 rows with missing severity target; filled 992 missing categoricals with `'Unknown'`; imputed 276 missing driver ages with median (35); normalized casing; removed constant column `data_source` |
| **Feature engineering** | Added `crash_hour`, `crash_month`, `crash_dow`, `is_weekend`, `time_of_day`, `age_group`, `severity_code`; final shape 3,007 × 35 |
| **ML features** | 21 input features: `crash_hour`, `crash_month`, `crash_dow`, `is_weekend`, `speed_limit_kmh`, `vehicles_involved`, `driver_age`, `road_class`, `road_surface`, `road_condition`, `junction`, `weather`, `lighting`, `vehicle_primary`, `alcohol_suspected`, `speeding_suspected`, `driver_gender`, `helmet_worn`, `province`, `time_of_day`, `age_group` |
| **SMOTE** | Applied to the **training set only** to address the Fatal class being only ~6.9% of records; test set remains unmodified |
| **Evaluation** | Precision, Recall, F1 per class; Macro F1 (unweighted across all 4 classes); overall accuracy; 602-record held-out test set |

---

## Exploratory Data Analysis

### Severity Distribution &amp; Accident Trends

<img src="screenshots/2.png" alt="Dashboard Overview — KPIs, accident trends by year, and severity donut chart" width="100%">

*KPI summary, severity donut (3,007 total; 44.9% damage-only, 35.0% minor injury, 13.3% serious, 6.9% fatal), and yearly grouped bar showing accident counts by severity class (2022–2025).*

---

### Temporal Patterns

<img src="screenshots/3.png" alt="Time of Day stacked bar, Monthly Pattern line chart, Hour × Day heatmap, and Highest-Risk Districts" width="100%">

*Top: Time-of-day stacked bar (Afternoon peak = 1,060 accidents, 35.3%) and monthly multi-line chart. Bottom: Hour × Day heatmap showing peak intensity around Wednesday 17:00–18:00. Right: District ranking panel (Gasabo 747, Nyarugenge 621, Kicukiro 529).*

<br>

<img src="screenshots/7.png" alt="Full Hour × Day heatmap and Time of Day stacked bar — Accident Trends section" width="100%">

*Full-resolution Hour × Day of Week heatmap. Deepest cells cluster at 17:00–18:00 on Wednesday and Friday. The 07:00–09:00 morning window is a consistent secondary band across all days.*

---

### Geographic &amp; Provincial Analysis

<img src="screenshots/8.png" alt="Severity Analysis — donut, provincial bar chart, severity by vehicle type" width="100%">

*Left: 3,007-record donut. Centre: Provincial grouped bar — Kigali City (1,897 / 63.1%) dwarfs all other provinces combined. Right: Severity by vehicle type stacked horizontal bar.*

---

### Accident Reports — Districts &amp; Trends

<img src="screenshots/4.png" alt="Accident Reports page — yearly grouped bar, monthly lines, and top-districts stacked bar" width="100%">

*Annual trend (2022–2025) by severity class (top left), monthly line chart (top right), and full 12-district horizontal bar (bottom) showing Gasabo, Nyarugenge, and Kicukiro as the three highest-volume districts.*

---

### Risk Factors &amp; Vehicle Involvement

<img src="screenshots/5.png" alt="Risk Analysis — vehicle type stacked bar and contributing factors mean severity chart" width="100%">

*Left: Vehicle-type stacked bar (Motorcycle leads by count at 982; Car second at 964). Right: Contributing factors chart — mean severity score per condition vs. the dataset average (0.82). Alcohol suspected (1.12) and dark-night lighting (1.11) sit furthest above the baseline.*

<br>

<img src="screenshots/9.png" alt="Contributing Factors — full chart with all 13 conditions labelled" width="100%">

*Full contributing factors chart with all 13 conditions labelled. The dotted baseline at 0.82 represents the dataset mean severity score (0 = Damage only, 3 = Fatal). Conditions above the line are associated with higher mean severity.*

---

### Static EDA Charts

The figures below are generated by `scripts/generate_eda.py` and saved to `outputs/figures/`.

<table>
<tr>
<td width="50%">
<img src="outputs/figures/09_risk_factors.png" alt="Risk factors mean severity score — static EDA chart" width="100%">
<br><sub><b>Risk factors</b> — mean severity score per condition (matplotlib / seaborn)</sub>
</td>
<td width="50%">
<img src="outputs/figures/feature_importance.png" alt="Random Forest feature importance" width="100%">
<br><sub><b>RF Feature Importance</b> — top predictors by mean decrease in impurity</sub>
</td>
</tr>
<tr>
<td width="50%">
<img src="outputs/figures/confusion_matrix_random_forest.png" alt="Random Forest confusion matrix" width="100%">
<br><sub><b>RF Confusion Matrix</b> — 602-record held-out test set</sub>
</td>
<td width="50%">
<img src="outputs/figures/confusion_matrix_xgboost.png" alt="XGBoost confusion matrix" width="100%">
<br><sub><b>XGBoost Confusion Matrix</b> — same held-out test set</sub>
</td>
</tr>
</table>

---

## Key Findings

> All figures below are verified against the cleaned dataset (`data/processed/accidents_clean.csv`). Where the written report (`report/project_report.md`) quotes a slightly different value, the data-verified figure is used and the discrepancy is noted.

### Geographic patterns

- **Kigali City** accounts for **1,897 of 3,007 records (63.1%)** of all recorded accidents, driven by higher traffic density and urban road use.
- Remaining provinces: Southern 363 (12.1%), Eastern 280 (9.3%), Western 246 (8.2%), Northern 221 (7.3%).
- Within Kigali, **Gasabo** (747), **Nyarugenge** (621), and **Kicukiro** (529) are the three highest-volume districts.

> *Note: The written project report quotes Kigali City at 1,910 / 63.5%. The actual cleaned dataset contains 1,897 records for Kigali City (63.1%). The dashboard and README use the data-verified figure.*

### Temporal patterns

- **17:00** is the single highest-risk hour by accident volume: **257 crashes** recorded at that hour across all years.
- The **07:00–09:00** morning window is a consistent secondary peak.
- **Afternoon** (12:00–17:59) accounts for 1,060 accidents — 35.3% of all records.
- **Dark-night accidents** carry a **12.7% fatal share**, more than double the **5.4%** observed in daylight — a 2.3× difference.

### Vehicles and demographics

- **Motorcycles** are involved in the most accidents: **982 records (32.7%)**.
- **Trucks** have the highest fatal rate per incident: **10.1%** (31 fatal from 308 truck-involved accidents).
- Drivers aged **18–34** appear most frequently in the dataset.

### Contributing risk factors

The contributing factors chart shows **mean severity score per condition** (scale: 0 = Damage only, 3 = Fatal), compared against the dataset average of **0.82**.

| Condition | Mean severity | vs. baseline |
|---|---|---|
| Alcohol suspected: Yes | 1.119 | +36% above |
| Lighting: Dark night | 1.106 | +35% above |
| Speeding suspected: Yes | 0.978 | +19% above |
| Weather: Rain | 0.961 | +17% above |
| Lighting: Dawn/Dusk | 0.916 | +12% above |
| Road condition: Wet | 0.913 | +11% above |
| *Dataset average* | *0.821* | — |
| Weather: Clear | 0.784 | −5% below |
| Lighting: Daylight | 0.754 | −8% below |

**These are associations, not causal relationships.** Conditions with higher mean severity scores appear alongside more severe accidents in this dataset, but the synthetic nature of the data limits any causal interpretation.

---

## Machine Learning

### Classification problem

The model predicts one of **four ordinal severity classes** from 21 accident features:

```
Damage only  →  Minor injury  →  Serious/grievous  →  Fatal
     0               1                  2               3
```

### Model comparison

| Metric | Random Forest | XGBoost |
|---|:---:|:---:|
| **Macro F1** | **0.320** | 0.265 |
| **Accuracy** | **41.0%** | 37.0% |
| Test set size | 602 records | 602 records |

### Per-class metrics — Random Forest

| Severity class | Precision | Recall | F1 | Test samples |
|---|:---:|:---:|:---:|:---:|
| Damage only | 0.51 | 0.54 | **0.52** | 270 |
| Minor injury | 0.38 | 0.37 | **0.38** | 211 |
| Serious/grievous | 0.25 | 0.23 | **0.24** | 80 |
| Fatal | 0.15 | 0.15 | **0.15** | 41 |

### Why performance is moderate — and why that is expected

Three compounding factors limit F1:

1. **Class imbalance.** Fatal accidents are only 6.9% of records. Even with SMOTE balancing the training set, the model still struggles on the rarest class. Fatal F1 = 0.15 means out of 41 fatal test cases, the model correctly flags only ~6.
2. **Synthetic data.** Real-world severity depends on factors not captured here (exact impact speed, medical response time, road geometry). The synthetic generation process approximates statistical distributions, not genuine causal mechanics.
3. **Hard problem.** No model trained on this feature set at this scale would score dramatically higher. The macro F1 of 0.32 is an honest reflection of what the data can support.

**Random Forest outperforms XGBoost** on this dataset. SMOTE-balanced, moderate-sized tabular data with ordinal relationships suits RF's ensemble averaging better than XGBoost's boosting strategy here.

> The models are **experimental classification tools and risk-pattern indicators**, not validated road-safety prediction systems. They must not be used for real decisions without validation against official accident records.

<img src="screenshots/11.png" alt="ML Predictions dashboard — model performance line chart and per-class metrics table" width="100%">

*Model Performance by Class (line chart) and per-class metrics table from the ML Predictions section of the dashboard. RF (green) consistently outperforms XGBoost (orange/red) across all four severity classes. Both models degrade sharply toward the Fatal class.*

---

## Interactive Dashboard

The dashboard is a **self-contained ~218 KB HTML file** — no server, no database, no installation required. Open it in any browser.

**[Live Demo →](https://road-sight-rwanda-ebon.vercel.app/dashboard)**

<img src="screenshots/2.png" alt="Dashboard Overview — KPIs, yearly trends, severity donut" width="100%">

### Dashboard sections

<table>
<tr>
<td width="50%">

**Overview**
KPI banner (3,007 records, fatal rate, model F1), accident trends by year, severity donut, time-of-day stacked bar, monthly pattern, hour × day heatmap, highest-risk districts panel.

**Accident Reports**
Yearly grouped bar, monthly multi-line chart, full 12-district stacked horizontal bar, by-province breakdown.

**Risk Analysis**
Vehicle-type stacked bar, contributing factors mean-severity chart.

**Geographic Analysis**
Provincial grouped bar, district ranking panel, severity-by-vehicle breakdown.

</td>
<td width="50%">

<img src="screenshots/6.png" alt="Accident Trends section — yearly and monthly charts" width="100%">

</td>
</tr>
<tr>
<td width="50%">

**Accident Trends**
Large yearly grouped bar, monthly pattern lines, full hour × day heatmap, time-of-day stacked bar.

**Severity Analysis**
Full donut, provincial comparison, severity-by-vehicle type.

**Contributing Factors**
Full 13-condition mean severity chart, vehicle breakdown.

**ML Predictions**
Model performance line chart (RF vs XGBoost), per-class metrics table with mini sparklines.

</td>
<td width="50%">

<img src="screenshots/10.png" alt="Contributing Factors and vehicle breakdown" width="100%">

</td>
</tr>
</table>

### Filters

All charts respond to three global filters: **Year** (2022, 2023, 2024, 2025), **Province** (all five), and **Severity class**. The KPI cards, district panel, and all Plotly charts update together when a filter changes.

---

## Technology Stack

| Category | Tool | Version |
|---|---|---|
| Language | Python | ≥ 3.10 |
| Data manipulation | pandas | ≥ 2.0 |
| Numerical computing | NumPy | ≥ 1.26 |
| Static visualisation | matplotlib | ≥ 3.8 |
| Statistical plots | seaborn | ≥ 0.13 |
| ML models | scikit-learn | ≥ 1.4 |
| Gradient boosting | XGBoost | ≥ 2.0 |
| Class imbalance | imbalanced-learn | ≥ 0.12 |
| Interactive charts | Plotly | ≥ 5.20 |
| Notebook environment | JupyterLab | ≥ 4.1 |
| Dashboard styling | Tailwind CSS | CDN 3.x |

---

## Project Structure

```
roadsight_rwanda/
│
├── data/
│   ├── raw/
│   │   └── rwanda_road_crashes_SYNTHETIC.csv   # Original synthetic dataset (756 KB)
│   └── processed/
│       └── accidents_clean.csv                 # Cleaned, feature-engineered (745 KB)
│
├── notebooks/
│   └── analysis.ipynb                          # Full pipeline: clean → EDA → model → dashboard
│
├── scripts/
│   ├── clean_data.py                           # Data cleaning pipeline
│   ├── generate_eda.py                         # Static EDA chart generation (11 figures)
│   ├── train_model.py                          # Model training + evaluation
│   └── build_premium_dashboard.py              # Interactive dashboard builder
│
├── outputs/
│   ├── figures/                                # 14 PNG charts (EDA + confusion matrices + feature importance)
│   └── models/
│       ├── model_results.json                  # Precision/recall/F1 for RF and XGBoost
│       └── label_encoder.pkl                   # Fitted label encoders (pkl files excluded from git)
│
├── dashboard/
│   ├── index.html                              # Landing page (~14 KB)
│   ├── dashboard.html                          # Interactive dashboard (~218 KB) ← open this
│   └── favicon.svg                             # Project icon
│
├── report/
│   ├── project_report.md                       # Full written report
│   └── cleaning_log.md                         # Step-by-step cleaning decisions
│
├── screenshots/                                # Dashboard and landing page screenshots
├── requirements.txt
└── .gitignore
```

---

## Installation &amp; Reproducibility

### Prerequisites

- Python 3.10 or higher
- Git
- A terminal

### 1 · Clone

```bash
git clone git@github.com:mug1sha/RoadSight-Rwanda.git
cd RoadSight-Rwanda
```

### 2 · Create and activate a virtual environment

```bash
python3 -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 3 · Install dependencies

```bash
pip install -r requirements.txt
```

### 4 · Register the Jupyter kernel

```bash
python -m ipykernel install --user \
  --name roadsight-rwanda \
  --display-name "Python (RoadSight Rwanda)"
```

### 5 · Run the pipeline

Each script is standalone. Run them in this order if starting from scratch:

```bash
# Step 1 — Clean the raw dataset → data/processed/accidents_clean.csv
python scripts/clean_data.py

# Step 2 — Generate static EDA charts → outputs/figures/
python scripts/generate_eda.py

# Step 3 — Train models + save artifacts → outputs/models/
python scripts/train_model.py

# Step 4 — Build the interactive dashboard → dashboard/dashboard.html
python scripts/build_premium_dashboard.py
```

### 6 · Open the dashboard locally

```bash
# macOS
open dashboard/dashboard.html

# Linux
xdg-open dashboard/dashboard.html

# Windows
start dashboard/dashboard.html
```

No server required. The dashboard is a fully self-contained HTML file.

### 7 · Run the full notebook

```bash
jupyter lab
```

Open `notebooks/analysis.ipynb` and select **"Python (RoadSight Rwanda)"** as the kernel.

---

## Data Integrity &amp; Limitations

### Dataset provenance

The dataset (`rwanda_road_crashes_SYNTHETIC.csv`) is **synthetic and simulated**. Every record originally carried the label *"SYNTHETIC — simulated, not real police data"* in the `data_source` column (dropped during cleaning as a constant column).

The dataset was generated for educational and analytical purposes as part of a university Big Data module. It is **not** official Rwanda National Police, RURA, or government accident data.

### Consequences for interpretation

| Limitation | Implication |
|---|---|
| Synthetic data | Observed patterns reflect the generation process, not necessarily real road conditions |
| Class imbalance | Fatal class (6.9%) under-represented; model performance on Fatal class is low (F1 = 0.15) |
| Dataset size | 3,007 records is modest for a four-class ML task; a larger real dataset would change results |
| Missing real-world features | Impact speed, seatbelt use, emergency response time, road geometry — none captured |
| Association ≠ causation | Higher severity scores associated with certain conditions do not prove those conditions cause severity |
| Geographic coverage | The distribution across provinces and districts reflects the synthetic generation, not actual crash geography |

### On model use

The Random Forest and XGBoost classifiers trained here are **experimental educational models**. They must not be used to inform real road-safety policy, enforcement deployment, or any operational decision without:

1. Validation against official Rwanda National Police accident records.
2. Independent statistical review.
3. Assessment by qualified road-safety professionals.

---

## Reports &amp; Documentation

| Document | Description |
|---|---|
| [`report/project_report.md`](report/project_report.md) | Full written report: problem definition, cleaning, EDA, modelling, recommendations |
| [`report/cleaning_log.md`](report/cleaning_log.md) | Step-by-step record of every cleaning decision |
| [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb) | Main Jupyter notebook — full end-to-end pipeline |
| [`dashboard/dashboard.html`](dashboard/dashboard.html) | Interactive dashboard (open locally) |
| [Live Dashboard](https://road-sight-rwanda-ebon.vercel.app/dashboard) | Deployed version on Vercel |

---

## Academic Context

<div align="center">

| | |
|---|---|
| **Course** | Big Data Analytics · 2026 |
| **Group** | D — Road Accident Risk Analysis in Rwanda |
| **Thematic area** | Public Safety |
| **Dataset** | Synthetic / simulated — not real police data |

*Models and findings produced here are educational decision-support exercises, not substitutes for real road-safety judgment or validated official data.*

</div>

---

<div align="center">

**RoadSight Rwanda &nbsp;·&nbsp; Group D &nbsp;·&nbsp; Big Data Project 2026**

*Python · Plotly · scikit-learn · XGBoost · Tailwind CSS*

</div>
