import matplotlib.pyplot as plt

# 设置绘图数据
intercept_val = "9.2810"
coef_val = "- 0.0001"
z_intercept = "(8.174)"
z_coef = "(-6.217)"
r2_val = "0.611"
adj_r2_val = "0.599"
f_val = "38.65"

# 创建画布
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.axis('off')

# 字体设置 (模拟截图中的无衬线字体)
font_args = {'family': 'sans-serif', 'size': 20, 'color': 'black'}
bold_font = {'family': 'sans-serif', 'size': 20, 'weight': 'bold', 'color': 'black'}

# 坐标定位 (归一化坐标 0-1)
y_line1 = 0.75  # 方程行
y_line2 = 0.55  # T值行
y_line3 = 0.35  # R平方行
y_line4 = 0.15  # F值行

col1_x = 0.05   # 第一列起始 (截距项)
col2_x = 0.45   # 第二列起始 (X变量项)

# 绘制第一行：方程 Y = ...
ax.text(col1_x, y_line1, f"Y={intercept_val}", **font_args)
ax.text(col2_x, y_line1, f"{coef_val}", **font_args)
# 绘制粗体变量名 X (对应原图中的 X2)
ax.text(col2_x + 0.18, y_line1, "X", **bold_font) 

# 绘制第二行：T值 (对齐在系数下方)
ax.text(col1_x, y_line2, f"Z={z_intercept}", **font_args)
ax.text(col2_x, y_line2, f"{z_coef}", **font_args)

# 绘制第三行：R平方
ax.text(col1_x, y_line3, f"R^2={r2_val}", **font_args)
ax.text(col2_x, y_line3, f"A-R^2={adj_r2_val}", **font_args)

# 绘制第四行：F值
ax.text(col1_x, y_line4, f"F = {f_val}", **font_args)

# 保存并显示
plt.tight_layout()
plt.savefig('regression_output.png', dpi=150, bbox_inches='tight')
plt.show()