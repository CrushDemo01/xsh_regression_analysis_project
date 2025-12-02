import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
import statsmodels.stats.diagnostic as dg
import matplotlib.pyplot as plt
import statsmodels.graphics.tsaplots as sgt

# ==========================================
# 核心修正：Mac 系统中文字体设置
# ==========================================
# 优先使用 Arial Unicode MS，如果没有则使用 Heiti TC
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC'] 
# 解决负号 '-' 显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False 

# 1. 读取数据
df = pd.read_csv('中国自然增长率及其相关数据.csv')

# 2. 定义变量 (基于您的最终模型: Y ~ 人均GDP)
y = df['人口自然增长率（%）']
X = df['人均GDP（元）']
X = sm.add_constant(X)

# 3. 拟合 OLS 回归模型
model = sm.OLS(y, X).fit()
residuals = model.resid

# ==========================================
# 方法一：图示法 (ACF 自相关图)
# ==========================================
plt.figure(figsize=(12, 5))

# 绘制残差序列图
plt.subplot(1, 2, 1)
plt.plot(residuals, marker='o', linestyle='-', color='steelblue')
plt.axhline(y=0, color='r', linestyle='--')
plt.title('Residuals Time Series (残差时序图)', fontsize=12) # 中文标题
plt.xlabel('Time (年份索引)')
plt.ylabel('Residuals (残差)')

# 绘制自相关函数图 (ACF)
plt.subplot(1, 2, 2)
sgt.plot_acf(residuals, lags=15, zero=False, ax=plt.gca())
plt.title('ACF Plot (残差自相关图)', fontsize=12) # 中文标题

plt.tight_layout()
plt.show()

# ==========================================
# 方法二：统计检验法
# ==========================================
print("\n========== 自相关性统计检验结果 ==========")

# 1. Durbin-Watson 检验
dw_stat = durbin_watson(residuals)
print(f"【Durbin-Watson 检验】")
print(f"  DW 统计量: {dw_stat:.4f}")
if 1.5 < dw_stat < 2.5:
    print("  >> 结论: DW值接近2，表明无明显自相关。")
elif dw_stat <= 1.5:
    print("  >> 结论: DW值较低 (<1.5)，提示存在【正自相关】(Positive Autocorrelation)。")
else:
    print("  >> 结论: DW值较高 (>2.5)，提示存在【负自相关】。")

print("-" * 30)

# 2. Breusch-Godfrey 检验 (LM 检验)
bg_test = dg.acorr_breusch_godfrey(model, nlags=1)
print(f"【Breusch-Godfrey 检验 (Lag=1)】")
print(f"  LM 统计量: {bg_test[0]:.4f}")
print(f"  P值 (P-value): {bg_test[1]:.4f}")

if bg_test[1] > 0.05:
    print("  >> 结论: P值 > 0.05，无法拒绝原假设。残差无自相关。")
else:
    print("  >> 结论: P值 < 0.05，拒绝原假设。残差存在【自相关】。")