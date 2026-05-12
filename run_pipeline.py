"""
Full pipeline test: Cell 1 + Cell 2 + Cell 3 (Advanced Stacking + Blending)
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ===== CELL 1: LOAD + MISSING =====
df_train = pd.read_csv('train.csv')
df_test = pd.read_csv('test.csv')
print(f'Raw Train: {df_train.shape}, Test: {df_test.shape}')

y_train_raw = df_train['SalePrice']
df_train.drop('SalePrice', axis=1, inplace=True)
ntrain = df_train.shape[0]
df_all = pd.concat([df_train, df_test], axis=0, ignore_index=True)

for col in ['PoolQC','MiscFeature','Alley','Fence','FireplaceQu','GarageType','GarageFinish','GarageQual','GarageCond','BsmtQual','BsmtCond','BsmtExposure','BsmtFinType1','BsmtFinType2','MasVnrType']:
    df_all[col] = df_all[col].fillna('None')
for col in ['GarageYrBlt','GarageCars','GarageArea','MasVnrArea','BsmtFinSF1','BsmtFinSF2','BsmtUnfSF','TotalBsmtSF','BsmtFullBath','BsmtHalfBath']:
    df_all[col] = df_all[col].fillna(0)
df_all['LotFrontage'] = df_all.groupby('Neighborhood')['LotFrontage'].transform(lambda x: x.fillna(x.median()))
for col in ['MSZoning','Utilities','Electrical','KitchenQual','Exterior1st','Exterior2nd','SaleType']:
    df_all[col] = df_all[col].fillna(df_all[col].mode()[0])
df_all['Functional'] = df_all['Functional'].fillna('Typ')

df_train = df_all[:ntrain].copy()
df_test = df_all[ntrain:].copy()
df_train['SalePrice'] = y_train_raw.values
print('Cell 1 DONE')

# ===== CELL 2: FEATURE ENGINEERING =====
y_train = np.log1p(df_train['SalePrice'])
df_all = pd.concat([df_train.drop('SalePrice', axis=1), df_test], axis=0, ignore_index=True)

df_all['TotalSF'] = df_all['TotalBsmtSF'] + df_all['1stFlrSF'] + df_all['2ndFlrSF']
df_all['HouseAge'] = df_all['YrSold'] - df_all['YearBuilt']
df_all['RemodAge'] = df_all['YrSold'] - df_all['YearRemodAdd']
df_all['TotalBath'] = df_all['FullBath'] + 0.5*df_all['HalfBath'] + df_all['BsmtFullBath'] + 0.5*df_all['BsmtHalfBath']
df_all['TotalPorchSF'] = df_all['OpenPorchSF'] + df_all['EnclosedPorch'] + df_all['3SsnPorch'] + df_all['ScreenPorch'] + df_all['WoodDeckSF']
for feat, col in [('HasPool','PoolArea'),('Has2ndFloor','2ndFlrSF'),('HasGarage','GarageArea'),('HasBsmt','TotalBsmtSF'),('HasFireplace','Fireplaces')]:
    df_all[feat] = (df_all[col] > 0).astype(int)

ids_test = df_all['Id'][ntrain:].values
df_all.drop('Id', axis=1, inplace=True)
df_all = pd.get_dummies(df_all, drop_first=True)

X_train = df_all[:ntrain].copy()
X_test = df_all[ntrain:].copy()
print(f'Cell 2 DONE - X_train={X_train.shape}, X_test={X_test.shape}')

# ===== CELL 3: ADVANCED STACKING + BLENDING =====
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.ensemble import GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import KFold, cross_val_score

# STEP 1: Outlier removal
outlier_mask = ~((X_train['GrLivArea'] > 4000) & (y_train < 12.6))
X_train_clean = X_train[outlier_mask].copy()
y_train_clean = y_train[outlier_mask].copy()
print(f'\nOutliers removed: {len(X_train) - len(X_train_clean)}')
print(f'X_train_clean: {X_train_clean.shape}')

# STEP 2: Models
xgb = XGBRegressor(n_estimators=3000, learning_rate=0.01, max_depth=4, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0, min_child_weight=3, random_state=42, n_jobs=-1, verbosity=0)
lgbm = LGBMRegressor(n_estimators=3000, learning_rate=0.01, max_depth=4, num_leaves=31, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0, min_child_samples=5, random_state=42, n_jobs=-1, verbose=-1)
cat = CatBoostRegressor(iterations=3000, learning_rate=0.02, depth=5, l2_leaf_reg=3, random_seed=42, verbose=False)
gbr = GradientBoostingRegressor(n_estimators=3000, learning_rate=0.01, max_depth=4, max_features='sqrt', min_samples_leaf=15, min_samples_split=10, loss='huber', random_state=42)
ridge_pipe = make_pipeline(RobustScaler(), RidgeCV(alphas=[0.01, 0.1, 1, 5, 10, 15, 30, 50, 100]))
lasso_pipe = make_pipeline(RobustScaler(), LassoCV(alphas=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 0.01], cv=5, max_iter=20000, random_state=42))
enet_pipe = make_pipeline(RobustScaler(), ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], alphas=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 0.01], cv=5, max_iter=20000, random_state=42))
svr_pipe = make_pipeline(RobustScaler(), SVR(C=20, epsilon=0.008, gamma=0.0003))

# STEP 3: CV from individual models
kf = KFold(n_splits=5, shuffle=True, random_state=42)
print('\n5-Fold CV Results (RMSE):')
print('=' * 50)
for name, mdl in [('XGBoost', xgb), ('LightGBM', lgbm), ('CatBoost', cat), ('GBR', gbr), ('Ridge', ridge_pipe), ('Lasso', lasso_pipe), ('ElasticNet', enet_pipe), ('SVR', svr_pipe)]:
    sc = cross_val_score(mdl, X_train_clean, y_train_clean, scoring='neg_mean_squared_error', cv=kf)
    rmse = np.sqrt(-sc)
    print(f'  {name:15s} => RMSE: {rmse.mean():.5f} (+/- {rmse.std():.5f})')

# STEP 4: Stacking
stack = StackingRegressor(
    estimators=[('xgb', xgb), ('lgbm', lgbm), ('cat', cat), ('gbr', gbr), ('ridge', ridge_pipe), ('lasso', lasso_pipe), ('enet', enet_pipe), ('svr', svr_pipe)],
    final_estimator=make_pipeline(RobustScaler(), LassoCV(alphas=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3], cv=5, max_iter=20000)),
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
    passthrough=False
)

stack_sc = cross_val_score(stack, X_train_clean, y_train_clean, scoring='neg_mean_squared_error', cv=KFold(n_splits=5, shuffle=True, random_state=42))
stack_rmse = np.sqrt(-stack_sc)
print(f'\n  {"STACKING":15s} => RMSE: {stack_rmse.mean():.5f} (+/- {stack_rmse.std():.5f})')
print('=' * 50)

# STEP 5: Fit all
print('\nFitting models on full data...')
stack.fit(X_train_clean, y_train_clean); print('  Stacking fitted')
xgb.fit(X_train_clean, y_train_clean); print('  XGBoost fitted')
lgbm.fit(X_train_clean, y_train_clean); print('  LightGBM fitted')
cat.fit(X_train_clean, y_train_clean); print('  CatBoost fitted')

# STEP 6: Blending
pred_stack = stack.predict(X_test)
pred_xgb = xgb.predict(X_test)
pred_lgbm = lgbm.predict(X_test)
pred_cat = cat.predict(X_test)

final_pred_log = 0.60*pred_stack + 0.15*pred_xgb + 0.15*pred_lgbm + 0.10*pred_cat
final_pred = np.expm1(final_pred_log)

print(f'\nBlended predictions: min=${final_pred.min():,.0f}, max=${final_pred.max():,.0f}')

# STEP 7: Export
submission = pd.DataFrame({'Id': ids_test, 'SalePrice': final_pred})
submission.to_csv('submission_top50.csv', index=False)
print(f'\nsubmission_top50.csv exported! Shape: {submission.shape}')
print(submission.head(10))
