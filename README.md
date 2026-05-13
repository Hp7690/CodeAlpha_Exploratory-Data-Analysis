# Titanic Exploratory Data Analysis

An exploratory data analysis (EDA) of the Titanic dataset to understand what factors affected survival on the ship.

**Author:** Harsh Pandey  
**Project:** CodeAlpha Internship - Task 2

## Overview

This project analyzes the Titanic dataset using Python with pandas, matplotlib, and seaborn to answer key questions about passenger survival:

1. **Did gender affect survival?** - Analysis by gender demographics
2. **Did ticket class matter?** - Comparison across passenger classes
3. **What was the age distribution?** - Age analysis of survivors vs non-survivors
4. **Did fare paid affect survival?** - Economic status correlation
5. **Which embarkation port mattered?** - Port of origin analysis
6. **Feature correlation** - Understanding relationships between variables

## Files

- `titanic_eda.py` - Main Python script for data analysis
- `titanic_dashboard.py` - Interactive Streamlit dashboard
- `Titanic-Dataset.csv` - Dataset file

## Requirements

- Python 3.8+
- pandas
- matplotlib
- seaborn
- streamlit (optional, for dashboard)

## Installation

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate

# Install dependencies
pip install pandas matplotlib seaborn streamlit
```

## Usage

### Run Analysis Script
```bash
python titanic_eda.py
```

### Run Interactive Dashboard
```bash
streamlit run titanic_dashboard.py
```

## Key Findings

- **Female survival rate:** ~74%
- **Male survival rate:** ~19%
- **1st Class survival:** ~63%
- **3rd Class survival:** ~24%
- Gender and class were the strongest survival factors on the Titanic

## Dataset Source

[Titanic Dataset - DataScienceDojo](https://www.kaggle.com/c/titanic)

---

**Internship Program:** CodeAlpha
