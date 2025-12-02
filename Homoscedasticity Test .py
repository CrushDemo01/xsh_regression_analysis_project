import pandas as pd
import statsmodels.api as sm
import statsmodels.stats.api as sms
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 读取数据
df = pd.read_csv('中国自然增长率及其相关数据.csv')

# 2. 定义变量 (基于您的最终模型)
# Y: 人口自然增长率
# X: 人均GDP (切记要添加常数项截距)
y = df['人口自然增长率（%）']
X = df['人均GDP（元）']
X = sm.add_constant(X)  # 这一步非常重要，statsmodels默认不含截距

# 3. 拟合 OLS 回归模型
model = sm.OLS(y, X).fit()

# ==========================================
# 方法一：图示法 (Residuals vs Fitted Plot)
# ==========================================
# 设置绘图风格
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# 获取拟合值和残差
fitted_values = model.fittedvalues
residuals = model.resid

# 绘制散点图
plt.scatter(fitted_values, residuals, alpha=0.7, color='steelblue')
plt.axhline(y=0, color='r', linestyle='--')  # 添加0水平线参考
plt.xlabel('Fitted Values (拟合值)', fontsize=12)
plt.ylabel('Residuals (残差)', fontsize=12)
plt.title('Residuals vs Fitted Plot (同方差性图示检验)', fontsize=14)

# 显示图形
plt.show()

# ==========================================
# 方法二：统计检验法 (Breusch-Pagan & White)
# ==========================================
print("\n========== 统计检验结果 ==========")

# 1. Breusch-Pagan 检验
# 原假设 H0: 误差项具有同方差性 (Homoscedasticity)
# 备择假设 H1: 误差项存在异方差性 (Heteroscedasticity)
bp_test = sms.het_breuschpagan(model.resid, model.model.exog)
print(f"【Breusch-Pagan 检验】")
print(f"  LM 统计量: {bp_test[0]:.4f}")
print(f"  P值 (P-value): {bp_test[1]:.4f}")
if bp_test[1] > 0.05:
    print("  >> 结论: P值 > 0.05，无法拒绝原假设。数据满足【同方差性】。")
else:
    print("  >> 结论: P值 < 0.05，拒绝原假设。数据存在【异方差性】。")

print("-" * 30)

# 2. White 检验 (比BP检验更通用，也更严格)
white_test = sms.het_white(model.resid, model.model.exog)
print(f"【White 检验】")
print(f"  LM 统计量: {white_test[0]:.4f}")
print(f"  P值 (P-value): {white_test[1]:.4f}")
if white_test[1] > 0.05:
    print("  >> 结论: P值 > 0.05，无法拒绝原假设。数据满足【同方差性】。")
else:
    print("  >> 结论: P值 < 0.05，拒绝原假设。数据存在【异方差性】。")
    