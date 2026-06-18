# ================================
# Feature Engineering
# BP Lifestyle Impact Project
# ================================

import pandas as pd

# -------------------------------
# Step 1: Load NHANES datasets
# -------------------------------

demo  = pd.read_sas("data/DEMO_L.xpt", format="xport")
bp    = pd.read_sas("data/BPXO_L.xpt", format="xport")
bmx   = pd.read_sas("data/BMX_L.xpt", format="xport")
diet  = pd.read_sas("data/DR1TOT_L.xpt", format="xport")
paq   = pd.read_sas("data/PAQ_L.xpt", format="xport")
sleep = pd.read_sas("data/SLQ_L.xpt", format="xport")

# -------------------------------
# Step 2: Select required columns
# -------------------------------

demo = demo[['SEQN', 'RIDAGEYR', 'RIAGENDR']]

bp = bp[['SEQN', 'BPXOSY1', 'BPXODI1']]

bmx = bmx[['SEQN', 'BMXBMI', 'BMXWAIST']]

diet = diet[['SEQN', 'DR1TSODI']]

# Physical activity (NHANES 2021–2023)
# PAD680 = minutes of moderate physical activity per week
paq = paq[['SEQN', 'PAD680']]

sleep = sleep[['SEQN', 'SLD012']]

# -------------------------------
# Step 3: Merge all datasets
# -------------------------------

df = demo.merge(bp, on='SEQN', how='inner')
df = df.merge(bmx, on='SEQN', how='inner')
df = df.merge(diet, on='SEQN', how='inner')
df = df.merge(paq, on='SEQN', how='inner')
df = df.merge(sleep, on='SEQN', how='inner')

# -------------------------------
# Step 4: Rename columns safely
# -------------------------------

df = df.rename(columns={
    'RIDAGEYR': 'Age',
    'RIAGENDR': 'Gender',
    'BPXOSY1': 'SBP',
    'BPXODI1': 'DBP',
    'BMXBMI': 'BMI',
    'BMXWAIST': 'Waist',
    'DR1TSODI': 'Sodium',
    'PAD680': 'PhysicalActivity',
    'SLD012': 'SleepHours'
})

# -------------------------------
# Step 5: Drop missing values
# -------------------------------

df = df.dropna()

# -------------------------------
# Step 6: Feature Engineering
# -------------------------------

# Diet category (user-friendly sodium representation)
def diet_category(sodium):
    if sodium < 1500:
        return 0   # Low salt
    elif sodium < 2300:
        return 1   # Moderate salt
    else:
        return 2   # High salt

df['DietCategory'] = df['Sodium'].apply(diet_category)

# Normalize physical activity
df['ActivityLevel'] = df['PhysicalActivity'] / 150.0

# Sleep quality feature
def sleep_quality(hours):
    if hours < 6:
        return 0   # Poor
    elif hours <= 8:
        return 1   # Good
    else:
        return 2   # Excessive

df['SleepQuality'] = df['SleepHours'].apply(sleep_quality)

# -------------------------------
# Step 7: Final feature selection
# -------------------------------

features = [
    'Age',
    'BMI',
    'Waist',
    'DietCategory',
    'ActivityLevel',
    'SleepQuality'
]

X = df[features]
y_sbp = df['SBP']
y_dbp = df['DBP']

# -------------------------------
# Step 8: Save processed dataset
# -------------------------------

df.to_csv("data/processed_bp_lifestyle.csv", index=False)

print("Feature engineering completed successfully")
print("Final dataset shape:", df.shape)
