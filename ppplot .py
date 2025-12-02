import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import numpy as np

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 准备数据与模型 (与之前步骤一致)
df = pd.read_csv('中国自然增长率及其相关数据.csv')
X = df[['国民总收入（亿元）', '居民消费价格指数增长率（%）', '人均GDP（元）']]
Y = df['人口自然增长率（%）']
X_const = sm.add_constant(X)
model = sm.OLS(Y, X_const).fit()

# 2. 获取标准化残差
# 标准化残差 = (残差 - 残差均值) / 残差标准差
residuals = model.resid
z_resid = (residuals - residuals.mean()) / residuals.std()

# 3. 绘制 P-P 图 (Probability-Probability Plot)
# 使用 statsmodels 的 ProbPlot 类
probplot = sm.ProbPlot(z_resid, fit=True)

plt.figure(figsize=(8, 6))
ax = plt.gca()

# ppplot 绘制累积概率对比
# line='45' 表示绘制 45度对角线
probplot.ppplot(line='45', ax=ax)

# 4. 美化图表 (模仿常见的 SPSS 风格)
plt.title('正态 P-P 图 - 回归标准化残差\n因变量: 人口自然增长率（%）', fontsize=12)
plt.xlabel('观测累积概率 (Observed Cum Prob)', fontsize=10)
plt.ylabel('期望累积概率 (Expected Cum Prob)', fontsize=10)

# 添加网格线
plt.grid(True, linestyle=':', alpha=0.6)
plt.savefig('标准正态 P-P 图.png', dpi=300, bbox_inches='tight')
# 显示图表
plt.show()