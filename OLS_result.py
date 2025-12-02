import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd
import statsmodels.api as sm

# 1. 加载数据
df = pd.read_csv('中国自然增长率及其相关数据.csv')
X = df[['国民总收入（亿元）', '居民消费价格指数增长率（%）', '人均GDP（元）']]
Y = df['人口自然增长率（%）']
X = sm.add_constant(X)
model = sm.OLS(Y, X).fit()

# 2. 获取 summary 的纯文本
summary_text = str(model.summary())

# 3. 设置中文字体路径（关键！）
# macOS PingFang SC 字体路径
font_path = "/System/Library/Fonts/PingFang.ttc"

# 创建 FontProperties 对象
font_prop = fm.FontProperties(fname=font_path)

# 4. 创建图像并保存
plt.figure(figsize=(12, 10))
plt.text(0.01, 0.99, summary_text,
         fontsize=10,
         fontproperties=font_prop,  # 使用指定字体
         verticalalignment='top',
         horizontalalignment='left',
         transform=plt.gca().transAxes,
         wrap=True)

plt.axis('off')  # 隐藏坐标轴
plt.tight_layout()
plt.savefig('regression_result_mpl.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ 图片已保存为 regression_result_mpl.png")