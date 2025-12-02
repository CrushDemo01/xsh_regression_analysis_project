import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

# 解决中文显示问题和负号问题 (适用于Mac/Linux)
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC'] 
plt.rcParams['axes.unicode_minus'] = False 

# 1. 读取数据
df = pd.read_csv('中国自然增长率及其相关数据.csv')

# 2. 定义变量 (基于您的最终模型: Y ~ 人均GDP)
y = df['人口自然增长率（%）']
X = df['人均GDP（元）']
X = sm.add_constant(X) # 添加截距项

# 3. 拟合 OLS 模型并应用 HAC 标准误
# cov_type='HAC': 开启 HAC 修正
# cov_kwds={'maxlags': 1}: 修正一阶自相关 (根据 BG/DW 检验结果，我们主要修正一阶问题)
hac_model = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': 1})

# 4. 打印修正后的模型总结
print(hac_model.summary())