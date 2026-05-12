"""
=============================================================================
AMES HOUSING - MISSING VALUES HANDLER
=============================================================================
Senior Data Scientist approach:
- Doc ky data_description.txt de hieu ngu nghia tung cot
- NaN o nhieu cot KHONG phai missing ma la "khong co feature do"
  (VD: PoolQC = NaN => nha khong co ho boi, fill 'None')
- Chi fill mean/median/mode cho nhung cot thuc su bi thieu du lieu
=============================================================================
"""

import pandas as pd
import numpy as np

# ============================================================================
# 1. LOAD DATA
# ============================================================================
train_path = r"c:\Users\phanb\Downloads\home-data-for-ml-course\train.csv"
test_path = r"c:\Users\phanb\Downloads\home-data-for-ml-course\test.csv"

df_train = pd.read_csv(train_path)
df_test = pd.read_csv(test_path)

print("=" * 60)
print("RAW DATA SHAPE")
print(f"  Train: {df_train.shape}")
print(f"  Test:  {df_test.shape}")
print("=" * 60)

# Tach target ra truoc khi xu ly
y_train = df_train['SalePrice']
df_train.drop('SalePrice', axis=1, inplace=True)

# Gop train + test de xu ly missing dong bo
ntrain = df_train.shape[0]
df_all = pd.concat([df_train, df_test], axis=0, ignore_index=True)

print(f"\nCombined shape: {df_all.shape}")
print(f"\n--- Missing values TRUOC khi xu ly (top 25) ---")
missing_before = df_all.isnull().sum()
missing_before = missing_before[missing_before > 0].sort_values(ascending=False)
print(missing_before.head(25))

# ============================================================================
# 2. XU LY MISSING VALUES - CATEGORICAL
#    Theo data_description.txt, cac cot sau co NA = "Khong co feature"
#    => Fill bang "None" (string)
# ============================================================================

# --- Nhom 1: NA = "Khong co" (theo mo ta ro rang trong data_description) ---

# Pool: NA = No Pool
df_all['PoolQC'] = df_all['PoolQC'].fillna('None')

# Miscellaneous: NA = None
df_all['MiscFeature'] = df_all['MiscFeature'].fillna('None')

# Alley: NA = No alley access
df_all['Alley'] = df_all['Alley'].fillna('None')

# Fence: NA = No Fence
df_all['Fence'] = df_all['Fence'].fillna('None')

# Fireplace: NA = No Fireplace
df_all['FireplaceQu'] = df_all['FireplaceQu'].fillna('None')

# --- Nhom 2: Garage - NA = No Garage ---
garage_cat_cols = ['GarageType', 'GarageFinish', 'GarageQual', 'GarageCond']
for col in garage_cat_cols:
    df_all[col] = df_all[col].fillna('None')

# GarageYrBlt: Khong co garage thi khong co nam xay => fill 0
df_all['GarageYrBlt'] = df_all['GarageYrBlt'].fillna(0)

# GarageCars, GarageArea: Khong co garage => 0
df_all['GarageCars'] = df_all['GarageCars'].fillna(0)
df_all['GarageArea'] = df_all['GarageArea'].fillna(0)

# --- Nhom 3: Basement - NA = No Basement ---
bsmt_cat_cols = ['BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2']
for col in bsmt_cat_cols:
    df_all[col] = df_all[col].fillna('None')

# Basement numeric: Khong co tang ham => dien tich = 0
bsmt_num_cols = ['BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
                 'BsmtFullBath', 'BsmtHalfBath']
for col in bsmt_num_cols:
    df_all[col] = df_all[col].fillna(0)

# --- Nhom 4: Masonry Veneer ---
# MasVnrType: NA thuong = None (khong co veneer)
df_all['MasVnrType'] = df_all['MasVnrType'].fillna('None')
# MasVnrArea: Khong co veneer => dien tich = 0
df_all['MasVnrArea'] = df_all['MasVnrArea'].fillna(0)

# ============================================================================
# 3. XU LY MISSING VALUES - CAC COT THUC SU BI THIEU
# ============================================================================

# LotFrontage: Dien tich mat tien - fill bang median theo Neighborhood
# (nha cung khu thuong co lot frontage tuong tu)
df_all['LotFrontage'] = df_all.groupby('Neighborhood')['LotFrontage'].transform(
    lambda x: x.fillna(x.median())
)

# MSZoning: Chi thieu o test set, fill bang mode
df_all['MSZoning'] = df_all['MSZoning'].fillna(df_all['MSZoning'].mode()[0])

# Utilities: Gan nhu toan bo la AllPub, fill mode
df_all['Utilities'] = df_all['Utilities'].fillna(df_all['Utilities'].mode()[0])

# Functional: Data description noi "Assume typical unless deductions are warranted"
df_all['Functional'] = df_all['Functional'].fillna('Typ')

# Electrical: 1 record thieu, fill mode (SBrkr pho bien nhat)
df_all['Electrical'] = df_all['Electrical'].fillna(df_all['Electrical'].mode()[0])

# KitchenQual: Fill mode
df_all['KitchenQual'] = df_all['KitchenQual'].fillna(df_all['KitchenQual'].mode()[0])

# Exterior1st, Exterior2nd: Fill mode
df_all['Exterior1st'] = df_all['Exterior1st'].fillna(df_all['Exterior1st'].mode()[0])
df_all['Exterior2nd'] = df_all['Exterior2nd'].fillna(df_all['Exterior2nd'].mode()[0])

# SaleType: Fill mode
df_all['SaleType'] = df_all['SaleType'].fillna(df_all['SaleType'].mode()[0])

# ============================================================================
# 4. VERIFY - Kiem tra con missing khong
# ============================================================================
missing_after = df_all.isnull().sum()
missing_after = missing_after[missing_after > 0].sort_values(ascending=False)

print(f"\n--- Missing values SAU khi xu ly ---")
if len(missing_after) == 0:
    print("SACH! Khong con missing value nao.")
else:
    print(f"Con {len(missing_after)} cot co missing:")
    print(missing_after)

# ============================================================================
# 5. TACH LAI TRAIN / TEST
# ============================================================================
df_train = df_all[:ntrain].copy()
df_test = df_all[ntrain:].copy()

# Gan lai target cho train
df_train['SalePrice'] = y_train.values

print(f"\n{'=' * 60}")
print("FINAL DATA SHAPE")
print(f"  Train: {df_train.shape}")
print(f"  Test:  {df_test.shape}")
print(f"{'=' * 60}")

# ============================================================================
# 6. PREVIEW
# ============================================================================
print("\ndf_train.head():")
print(df_train.head())

print("\n\nKiem tra cac cot da xu ly (sample):")
check_cols = ['PoolQC', 'Alley', 'Fence', 'FireplaceQu', 'GarageType',
              'BsmtQual', 'MasVnrType', 'LotFrontage', 'MasVnrArea']
print(df_train[check_cols].head(10))

print("\n\ndf_train.info():")
print(df_train.info())
