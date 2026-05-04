# Coupled Modelling of Coal Fire Propagation and Mining-Induced Subsidence using a Composite Risk Index (CRI)

**Bachelor Thesis Project — Mining Engineering**
*Inspired by real-world conditions at Jharia Coalfield, Jharkhand, India*

---

## Problem Statement

Jharia Coalfield, one of India's largest coking coal reserves, faces a dual hazard:

1. **Coal Fire Propagation** — Underground coal seam fires have burned for over a century, raising subsurface temperatures to critical levels (>200 °C in some areas), releasing toxic gases, and destabilising the ground.
2. **Mining-Induced Subsidence** — The thermal stress from fires, combined with historical bord-and-pillar mining, causes progressive surface cracking and land subsidence, endangering settlements and infrastructure.

These two phenomena are **coupled** — fire increases temperature → thermal expansion widens cracks → subsidence accelerates → fresh oxygen ingress intensifies the fire. Existing studies treat them independently. This project addresses that gap by constructing a **Composite Risk Index (CRI)** that simultaneously quantifies both hazards and identifies high-priority intervention zones.

---

## Composite Risk Index (CRI)

### Indices
| Index | Formula | Represents |
|-------|---------|-----------|
| **FI** — Fire Index | `temperature / max(temperature)` | Coal fire intensity |
| **SI** — Subsidence Index | `crack_width / max(crack_width)` | Surface deformation severity |
| **GI** — Gas Index | `methane / max(methane)` | Atmospheric methane hazard |

### CRI Formula
```
CRI = w_FI × FI  +  w_SI × SI  +  w_GI × GI
```

Default weights: `w_FI = 0.40`, `w_SI = 0.40`, `w_GI = 0.20`

### Risk Classification
| CRI Score | Risk Level |
|-----------|-----------|
| > 0.70 | 🔴 High Risk |
| 0.40 – 0.70 | 🟠 Medium Risk |
| < 0.40 | 🟢 Low Risk |

---

## Data-Driven Weight Derivation

The weights are **not assumed** — they are derived using four complementary methods:

### 1. Correlation-Based Weights
Absolute Pearson correlations of FI, SI, GI with the hazard proxy (crack width) are computed and normalised to sum to 1. Variables with stronger empirical association receive higher weights.

### 2. Regression-Based Weights (OLS Beta Weights)
A standardised multiple linear regression predicts crack width from temperature and methane. The resulting beta coefficients (scale-free) are normalised into weights — a methodology supported by Nathans et al. (2012).

### 3. AHP — Analytic Hierarchy Process (Saaty, 1980)
Expert pairwise comparisons encode domain knowledge:
- Fire intensity ≈ Subsidence severity (equal importance)
- Fire intensity > Gas concentration (Fire 3× more important)
- Subsidence > Gas concentration (Subsidence 3× more important)

The eigenvector of the pairwise matrix yields the priority weights. Consistency Ratio (CR) < 0.10 confirms matrix consistency.

### 4. Sensitivity Analysis
Each weight is perturbed by ±10 % and the percentage of sample points that change risk class is recorded — quantifying the robustness of the index (OECD Handbook on Composite Indicators, Nardo et al., 2005).

---

## Project Structure

```
BTP_APP/
├── main.py               ← Dataset generation, modelling, weight derivation,
│                           plots, and Folium map
├── app.py                ← Streamlit interactive dashboard
├── requirements.txt      ← Python dependencies
├── README.md             ← This file
│
│   (Generated after running main.py)
├── coal_mine_data.csv    ← Synthetic dataset (130 rows)
├── scatter.png           ← Temperature vs crack width coloured by CRI
├── hist.png              ← CRI distribution histogram
├── heatmap.png           ← Pearson correlation heatmap
├── weight_comparison.png ← Comparison of all four weight methods
├── sensitivity.png       ← Sensitivity analysis bar chart
└── map.html              ← Interactive Folium risk map
```

---

## How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Run the analysis pipeline
```bash
python main.py
```
This generates:
- `coal_mine_data.csv` — synthetic dataset
- `scatter.png`, `hist.png`, `heatmap.png` — analysis plots
- `weight_comparison.png`, `sensitivity.png` — weight analysis plots
- `map.html` — interactive spatial risk map

### Step 3 — Launch the interactive dashboard
```bash
streamlit run app.py
```
Open the URL shown in the terminal (usually `http://localhost:8501`).

---

## Key References

- Saaty, T.L. (1980). *The Analytic Hierarchy Process*. McGraw-Hill.
- Nardo, M. et al. (2005). *Handbook on Constructing Composite Indicators*. OECD Statistics Working Paper.
- Nathans, L.L. et al. (2012). Interpreting multiple linear regression: A guidebook. *Practical Assessment, Research & Evaluation*, 17(9).
- Stracher, G.B. & Taylor, T.P. (2004). Coal fires burning out of control around the world. *International Journal of Coal Geology*, 59(1–2), 7–17.
- Singh, R.P. et al. (2007). Fires in Jharia coalfields of India. *Natural Hazards*, 40, 5–14.

---

## Thesis Defence Statement

> *"The CRI weights are not arbitrarily assumed. They are systematically derived using four independent methods — Pearson correlation analysis, standardised OLS regression (beta weights), the Analytic Hierarchy Process (Saaty, 1980), and sensitivity analysis validated per the OECD Composite Indicators Handbook (Nardo et al., 2005). The AHP weights (FI ≈ 0.43, SI ≈ 0.43, GI ≈ 0.14) are recommended as the primary set due to their theoretical grounding and confirmed matrix consistency (CR < 0.10)."*
