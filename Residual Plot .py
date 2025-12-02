import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

# 读取数据
df = pd.read_csv('中国自然增长率及其相关数据.csv')

# --- 关键：设置中文字体，防止乱码 ---
# Windows 系统通常使用 SimHei，Mac 系统通常使用 Arial Unicode MS 或 Heiti TC
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示问题

# 1. 重新运行回归模型以获取数据
X = df[['国民总收入（亿元）', '居民消费价格指数增长率（%）', '人均GDP（元）']]
Y = df['人口自然增长率（%）']
X_const = sm.add_constant(X)
model = sm.OLS(Y, X_const).fit()

# 2. 计算标准化预测值和标准化残差
# 获取预测值和残差
fitted_vals = model.fittedvalues
residuals = model.resid

# 进行标准化 (Z-score)
# 标准化预测值 = (预测值 - 均值) / 标准差
z_pred = (fitted_vals - fitted_vals.mean()) / fitted_vals.std()
# 标准化残差 = (残差 - 均值) / 标准差
z_resid = (residuals - residuals.mean()) / residuals.std()

# 3. 绘制散点图
plt.figure(figsize=(8, 6))
plt.scatter(z_pred, z_resid, alpha=0.7)
plt.axhline(y=0, color='r', linestyle='--', linewidth=1) # 添加 y=0 的辅助线

# 设置标签（模仿 SPSS 风格）
plt.title('因变量: 人口自然增长率（%）')
plt.xlabel('回归标准化预测值 (Regression Standardized Predicted Value)')
plt.ylabel('回归标准化残差 (Regression Standardized Residual)')

plt.grid(True, linestyle=':', alpha=0.6)
plt.savefig('标准化残差散点图.png', dpi=300, bbox_inches='tight')
plt.show()