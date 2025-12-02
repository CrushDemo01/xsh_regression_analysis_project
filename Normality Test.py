import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.stattools import jarque_bera
import numpy as np

# 1. 读取数据
df = pd.read_csv('中国自然增长率及其相关数据.csv')

# 2. 定义变量 (基于您的最终模型: Y ~ 人均GDP)
y = df['人口自然增长率（%）']
X = df['人均GDP（元）']
X = sm.add_constant(X)  # 务必添加截距

# 3. 拟合 OLS 回归模型以获取残差
model = sm.OLS(y, X).fit()
residuals = model.resid

# ==========================================
# 方法一：图示法 (直方图 & Q-Q图)
# ==========================================
plt.figure(figsize=(14, 6))

# 子图1: 残差直方图 + 正态分布拟合线
plt.subplot(1, 2, 1)
sns.histplot(residuals, kde=True, stat="density", color="skyblue", label="Residuals", alpha=0.6)
# 绘制标准正态分布曲线作为参考
xmin, xmax = plt.xlim()
x = np.linspace(xmin, xmax, 100)
p = stats.norm.pdf(x, residuals.mean(), residuals.std())
plt.plot(x, p, 'r', linewidth=2, label="Normal Distribution")
plt.title('Histogram of Residuals (直方图)', fontsize=14)
plt.legend()

# 子图2: Q-Q 图 (Quantile-Quantile Plot)
plt.subplot(1, 2, 2)
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q Plot (正态概率图)', fontsize=14)

plt.tight_layout()
plt.show()

# ==========================================
# 方法二：统计检验法 (Shapiro-Wilk & Jarque-Bera)
# ==========================================
print("\n========== 正态性统计检验结果 ==========")

# 1. Shapiro-Wilk 检验 (适用于小样本, N < 50 效果最佳)
# H0: 残差服从正态分布
shapiro_test = stats.shapiro(residuals)
print(f"【Shapiro-Wilk 检验】")
print(f"  W 统计量: {shapiro_test.statistic:.4f}")
print(f"  P值 (P-value): {shapiro_test.pvalue:.4f}")
if shapiro_test.pvalue > 0.05:
    print("  >> 结论: P值 > 0.05，无法拒绝原假设。残差服从【正态分布】。")
else:
    print("  >> 结论: P值 < 0.05，拒绝原假设。残差不服从【正态分布】。")

print("-" * 30)

# 2. Jarque-Bera 检验 (基于偏度和峰度)
# H0: 残差服从正态分布 (偏度=0, 峰度=3)
jb_test = jarque_bera(residuals)
print(f"【Jarque-Bera 检验】")
print(f"  JB 统计量: {jb_test[0]:.4f}")
print(f"  P值 (P-value): {jb_test[1]:.4f}")
print(f"  偏度 (Skewness): {jb_test[2]:.4f}")
print(f"  峰度 (Kurtosis): {jb_test[3]:.4f}")

if jb_test[1] > 0.05:
    print("  >> 结论: P值 > 0.05，无法拒绝原假设。残差服从【正态分布】。")
else:
    print("  >> 结论: P值 < 0.05，拒绝原假设。残差不服从【正态分布】。")