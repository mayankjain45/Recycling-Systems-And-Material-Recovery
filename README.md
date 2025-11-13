# RECYCLING SYSTEMS AND MATERIAL RECOVERY (Boralesgamuwa Dataset)

## 📘 Project Overview
This project analyzes municipal waste data from Boralesgamuwa (2012–2018) to estimate how much waste can be recovered or recycled.  
The goal is to clean the data, standardize waste types, simulate recovery rates, and visualize recovery efficiency using Python.

---

## 🎯 Problem Statement
Municipal waste data is often unorganized and underused.  
Authorities face difficulty in understanding:
- How much waste is collected and recovered,
- Which types of waste have higher recycling potential,
- How recovery trends change over the years.

This project solves the problem by providing a **data-driven model** to calculate and visualize recovery efficiency.

---

## ⚙️ Technologies Used
- **Python 3**
- **Pandas** – Data cleaning and analysis  
- **Matplotlib** / **Seaborn** – Data visualization  
- **NumPy** – Numeric operations  
- **OS, Time** – File handling and timestamping  

---

## 🧠 How It Works
1. **Load the Dataset** – Reads a CSV file containing waste collection data.  
2. **Clean the Data** – Removes missing or incorrect values.  
3. **Standardize Waste Types** – Maps raw waste labels to categories like Organic, MSW, Plastics, etc.  
4. **Simulate Recovery** – Applies recovery rates (10%, 25%, etc.) to estimate recovered quantities.  
5. **Summarize** – Calculates total collected, recovered, and recovery efficiency.  
6. **Visualize** – Creates two plots:
   - Recovery Efficiency (Bar Chart)
   - Year-wise Recovered Mass (Line Chart)

---

## 📊 Outputs
- **`figure_1_recovery_efficiency.png`** – Shows recovery efficiency of each waste type.  
- **`figure_2_year_wise_mass.png`** – Shows recovered mass by year.  
- **CSV Files** – Contain summary tables of collected and recovered waste.

---

## 🧾 Formulas Used
- **Recovery Rate (R)** = (Recovered / Collected) × 100  
- **Recovery Efficiency (η)** = (Actual Recovery / Expected Recovery) × 100  

Where:
- `Qc` = Quantity collected  
- `Qr` = Quantity recovered  
- `M` = Mass of recyclable waste  
- `T` = Time of collection or processing  

---

## 🚀 How to Run the Project
1. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn
