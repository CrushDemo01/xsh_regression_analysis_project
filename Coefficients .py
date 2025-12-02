import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# 1. 准备数据
df = pd.read_csv('中国自然增长率及其相关数据.csv')
X = df[['国民总收入（亿元）', '居民消费价格指数增长率（%）', '人均GDP（元）']]
Y = df['人口自然增长率（%）']
X_const = sm.add_constant(X) # 添加截距项

# 2. 建立回归模型
model = sm.OLS(Y, X_const).fit()

# 3. 计算 VIF 和 容差 (Tolerance)
# VIF 计算通常只针对自变量，不需要截距项，但statsmodels实现需要矩阵包含常数项
vif_data = pd.DataFrame()
vif_data["变量"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
# 注意：这里我们使用原始X矩阵计算VIF（不含常数项的简化计算，或者含常数项的标准计算）
# 更严谨的做法是包含常数项计算，如下：
vif_items = [variance_inflation_factor(X_const.values, i) for i in range(X_const.shape[1])]
# 剔除截距项的VIF（通常不关注截距的VIF）
vif_values = vif_items[1:] 

# 4. 整合结果
# 提取回归系数、标准误、t值、P值
summary_df = pd.DataFrame({
    '非标准化系数 (B)': model.params.values[1:], # 跳过截距
    '标准误 (Std. Error)': model.bse.values[1:],
    '标准化系数 (Beta)': model.t_test(np.eye(len(model.params))).effect[1:] * (X.std() / Y.std()).values, # 近似计算
    't': model.tvalues.values[1:],
    'Sig. (P值)': model.pvalues.values[1:],
    'VIF': vif_values,
    '容差 (Tolerance)': [1/v for v in vif_values]
}, index=X.columns)

# 添加截距行 (截距没有VIF)
intercept_row = pd.DataFrame({
    '非标准化系数 (B)': [model.params[0]],
    '标准误 (Std. Error)': [model.bse[0]],
    '标准化系数 (Beta)': [None],
    't': [model.tvalues[0]],
    'Sig. (P值)': [model.pvalues[0]],
    'VIF': [None],
    '容差 (Tolerance)': [None]
}, index=['(常量)'])

final_table = pd.concat([intercept_row, summary_df])

# 格式化显示（保留3位小数）
print("回归系数表 (包含共线性诊断)：")
print(final_table.round(3).fillna('-'))