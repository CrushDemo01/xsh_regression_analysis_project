import pandas as pd
import statsmodels.api as sm

# 1. 读取数据
df = pd.read_csv('中国自然增长率及其相关数据.csv')

# 2. 数据筛选：剔除 2020-2024 年的数据 (只保留 1988-2019)
# 这一步是稳健性检验的核心：排除疫情和近期人口负增长的极端值影响
df_robust = df[df['年份'] <= 2019].copy()

# 3. 定义变量
y_robust = df_robust['人口自然增长率（%）']
X_robust = df_robust['人均GDP（元）']
X_robust = sm.add_constant(X_robust) # 添加截距

# 4. 拟合模型 (保持与主模型一致，使用 HAC 稳健标准误)
# 如果主模型用了 HAC，稳健性检验也最好用 HAC，以增强说服力
model_robust = sm.OLS(y_robust, X_robust).fit(cov_type='HAC', cov_kwds={'maxlags': 1})

# 5. 打印结果
print(model_robust.summary())