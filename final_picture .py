import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 设置绘图风格与字体 (解决中文乱码)
# ==========================================
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")
# 适配 Mac (Arial Unicode MS) 和 Windows (SimHei)
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'Heiti TC']
plt.rcParams['axes.unicode_minus'] = False 

# 1. 读取数据
df = pd.read_csv('中国自然增长率及其相关数据.csv')

# 2. 绘制散点图 (实际数据)
sns.scatterplot(
    x='人均GDP（元）', 
    y='人口自然增长率（%）', 
    data=df, 
    color='steelblue', 
    s=100, 
    alpha=0.7, 
    label='实际观测值 (1988-2024)'
)

# 3. 绘制拟合线与置信区间
# 注意：HAC 修正不改变系数，因此拟合线位置不变，ci=95 展示 95% 置信区间
sns.regplot(
    x='人均GDP（元）', 
    y='人口自然增长率（%）', 
    data=df, 
    scatter=False, 
    color='darkred', 
    line_kws={'linewidth': 2.5}, 
    label='HAC修正拟合趋势线'
)

# 4. 图表修饰
plt.title('最终模型拟合效果：人口自然增长率 vs 人均GDP', fontsize=16, fontweight='bold')
plt.xlabel('人均GDP (元)', fontsize=13)
plt.ylabel('人口自然增长率 (%)', fontsize=13)

# 添加模型公式标注 (基于之前的回归结果)
plt.text(x=df['人均GDP（元）'].min(), y=2, 
         s=r'$Y = 9.28 - 0.00014 \times X$' + '\n' + r'$R^2 = 0.611$ (HAC Robust)', 
         fontsize=12, 
         bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="black", alpha=0.8))

plt.legend(loc='upper right', frameon=True)
plt.tight_layout()
plt.show()