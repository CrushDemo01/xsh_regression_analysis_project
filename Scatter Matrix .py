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

# 选取需要分析的变量
vars_to_plot = ['人口自然增长率（%）', '国民总收入（亿元）', '居民消费价格指数增长率（%）', '人均GDP（元）']

# 使用 Seaborn 绘制矩阵图
sns.set_context("notebook") # 设置图形上下文
# 注意：sns默认主题可能会覆盖中文字体设置，需重新指定字体或使用默认style
sns.pairplot(df[vars_to_plot], kind='reg', diag_kind='kde', height=2.5) 

plt.suptitle('变量间散点矩阵图', y=1.02) # 添加总标题
plt.savefig('变量间散点矩阵图.png', dpi=300, bbox_inches='tight')
plt.show()