import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import LabelEncoder
from scipy.stats import entropy
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: 加载数据
print("+++++++ 示例 3: 特征筛选Python +++++++")
print("Step 1. 加载数据...")
fn = 'input/iris.arff'
if not os.path.exists(fn):
    raise FileNotFoundError(f"找不到文件: {fn}")

data, meta = arff.loadarff(fn)
df = pd.DataFrame(data)
print(f"加载成功: {len(df)} 实例, {len(meta._attributes)} 属性")


# Step 1.5: 实现Gain Ratio评分函数
def gain_ratio_score(X, y):
    """
    计算每个特征的增益比(Gain Ratio)
    Gain Ratio = Information Gain / Split Information
    """
    n_samples, n_features = X.shape
    scores = np.zeros(n_features)

    # 计算目标变量的熵
    target_entropy = entropy(np.bincount(y) / len(y))

    for i in range(n_features):
        feature_values = X.iloc[:, i]

        # 离散化连续特征（用于计算信息增益）
        # 使用十分位数进行离散化
        if len(np.unique(feature_values)) > 10:
            feature_discrete = pd.cut(feature_values, bins=10, labels=False)
        else:
            feature_discrete = feature_values

        # 计算信息增益
        info_gain = target_entropy
        split_info = 0

        # 按特征值分组计算
        for value in np.unique(feature_discrete):
            mask = (feature_discrete == value)
            subset_y = y[mask]
            if len(subset_y) > 0:
                subset_prob = len(subset_y) / len(y)
                subset_entropy = entropy(np.bincount(subset_y) / len(subset_y))
                info_gain -= subset_prob * subset_entropy
                split_info -= subset_prob * np.log2(subset_prob)

        # 计算增益比 (避免除以0)
        if split_info > 0:
            scores[i] = info_gain / split_info
        else:
            scores[i] = 0

    return scores


# Step 2: 特征筛选
print("Step 2. 特征筛选...")
k = 2 # Ranker: numToSelect
X = df.drop('class', axis=1)  # 特征
y = LabelEncoder().fit_transform(df['class'])  # 标签编码

# 方法1: InfoGainAttributeEval (mutual_info_classif)
print("\n--- 方法1: InfoGain ---")
selector1 = SelectKBest(score_func=mutual_info_classif, k=k)
X_reduced1 = selector1.fit_transform(X, y)
scores1 = dict(zip(X.columns, selector1.scores_))
print("属性排名 (InfoGain 分数, 高→低):")
for col in sorted(scores1, key=scores1.get, reverse=True):
    print(f"  {col}: {scores1[col]:.4f}")
selected_cols1 = X.columns[selector1.get_support()].tolist()
print(f"选 {k} 特征: {selected_cols1}")

# 方法2: GainRatioAttributeEval
print("\n--- 方法2: Gain Ratio ---")
# 使用自定义的gain_ratio_score函数
gain_ratio_scores = gain_ratio_score(X, y)
scores2 = dict(zip(X.columns, gain_ratio_scores))

# 手动选择top k特征（因为SelectKBest需要特定的函数格式）
sorted_features = sorted(scores2.items(), key=lambda x: x[1], reverse=True)
selected_cols2 = [feature for feature, score in sorted_features[:k]]
X_reduced2 = X[selected_cols2].values

print("属性排名 (Gain Ratio 分数, 高→低):")
for col in sorted(scores2, key=scores2.get, reverse=True):
    print(f"  {col}: {scores2[col]:.4f}")
print(f"选 {k} 特征: {selected_cols2}")

# Step 3: 保存新数据到 output/lab1_3
print("Step 3. 保存 reduced.arff ...")
output_dir = 'output/lab1_3'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)


# 通用保存函数
def save_reduced_arff(X_reduced, selected_cols, output_fn, fn, method_name):
    header = []
    with open(fn, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for line in lines:
            if line.strip().startswith('@DATA'):
                break
            if line.strip().startswith('@ATTRIBUTE') and 'class' not in line:
                continue  # 跳过未选特征
            header.append(line)

    # 添加选中的属性定义
    for col in selected_cols:
        header.append(f"@ATTRIBUTE {col} REAL\n")
    header.append("@ATTRIBUTE class {Iris-setosa,Iris-versicolor,Iris-virginica}\n")
    header.append("@DATA\n")

    # 写数据
    with open(output_fn, 'w', encoding='utf-8') as f:
        f.writelines(header)
        for i in range(len(df)):
            row_str = [f"{X_reduced[i, j]:.6g}" for j in range(k)] + [str(df.iloc[i]['class'])]
            f.write(','.join(row_str) + '\n')

    print(f"DataSink.write ({method_name}): {output_fn} (从 {len(df.columns) - 1} 减到 {k} 特征)")


# 保存方法1
reduced_fn1 = os.path.join(output_dir, 'iris_reduced_InfoGain.arff')
save_reduced_arff(X_reduced1, selected_cols1, reduced_fn1, fn, "InfoGain")

# 保存方法2
reduced_fn2 = os.path.join(output_dir, 'iris_reduced_GainRatio.arff')
save_reduced_arff(X_reduced2, selected_cols2, reduced_fn2, fn, "GainRatio")

# Step 4: 数据可视化
print("Step 4. 数据可视化...")
df['class_str'] = df['class'].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else str(x))

# 1. 条形图 (bar): 两个方法的特征分数
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
# 方法1: InfoGain
bars1 = axs[0].bar(scores1.keys(), scores1.values(), color='skyblue')
axs[0].set_title('InfoGain Feature Scores')
axs[0].set_ylabel('Mutual Information Score')
axs[0].tick_params(axis='x', rotation=45)
# 高亮选中的特征
for i, col in enumerate(scores1.keys()):
    if col in selected_cols1:
        bars1[i].set_color('red')

# 方法2: Gain Ratio
bars2 = axs[1].bar(scores2.keys(), scores2.values(), color='lightcoral')
axs[1].set_title('Gain Ratio Feature Scores')
axs[1].set_ylabel('Gain Ratio Score')
axs[1].tick_params(axis='x', rotation=45)
# 高亮选中的特征
for i, col in enumerate(scores2.keys()):
    if col in selected_cols2:
        bars2[i].set_color('red')

plt.tight_layout()
scores_path = os.path.join(output_dir, 'iris_feature_scores.png')
plt.savefig(scores_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"特征分数条形图保存: {scores_path}")

# 2. 散点图 (scatter): 选特征 vs class (方法1选的top2)
if len(selected_cols1) >= 2:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x=selected_cols1[0], y=selected_cols1[1], hue='class_str', palette='Set1', s=50)
    plt.title(f'Scatter: {selected_cols1[0]} vs {selected_cols1[1]} by Class\n(InfoGain Selected Features)')
    plt.xlabel(selected_cols1[0])
    plt.ylabel(selected_cols1[1])
    plt.legend(title='Class')
    plt.tight_layout()
    scatter_path1 = os.path.join(output_dir, 'iris_InfoGain_scatter.png')
    plt.savefig(scatter_path1, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"InfoGain选特征散点图保存: {scatter_path1}")

# 3. 散点图 (scatter): 选特征 vs class (方法2选的top2)
if len(selected_cols2) >= 2:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x=selected_cols2[0], y=selected_cols2[1], hue='class_str', palette='Set1', s=50)
    plt.title(f'Scatter: {selected_cols2[0]} vs {selected_cols2[1]} by Class\n(Gain Ratio Selected Features)')
    plt.xlabel(selected_cols2[0])
    plt.ylabel(selected_cols2[1])
    plt.legend(title='Class')
    plt.tight_layout()
    scatter_path2 = os.path.join(output_dir, 'iris_GainRatio_scatter.png')
    plt.savefig(scatter_path2, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Gain Ratio选特征散点图保存: {scatter_path2}")

# 4. 保存特征选择统计信息
print("Step 5. 保存统计信息...")
stats_path = os.path.join(output_dir, 'feature_selection_stats.txt')
with open(stats_path, 'w', encoding='utf-8') as f:
    f.write("=== 特征选择统计信息 ===\n")
    f.write(f"数据集: iris.arff\n")
    f.write(f"原始特征数量: {len(df.columns) - 1}\n")
    f.write(f"目标特征数量: {k}\n")
    f.write(f"实例数量: {len(df)}\n\n")

    f.write("方法1: InfoGain (Mutual Information)\n")
    f.write("特征排名 (高→低):\n")
    for col in sorted(scores1, key=scores1.get, reverse=True):
        selected = "✓" if col in selected_cols1 else ""
        f.write(f"  {col}: {scores1[col]:.6f} {selected}\n")

    f.write(f"\n选中的特征: {', '.join(selected_cols1)}\n\n")

    f.write("方法2: Gain Ratio\n")
    f.write("特征排名 (高→低):\n")
    for col in sorted(scores2, key=scores2.get, reverse=True):
        selected = "✓" if col in selected_cols2 else ""
        f.write(f"  {col}: {scores2[col]:.6f} {selected}\n")

    f.write(f"\n选中的特征: {', '.join(selected_cols2)}\n\n")

    f.write("两种方法共同选中的特征:\n")
    common_features = set(selected_cols1) & set(selected_cols2)
    if common_features:
        for feature in common_features:
            f.write(f"  - {feature}\n")
    else:
        f.write("  无共同选中的特征\n")

    f.write(f"\n备注:\n")
    f.write(f"- InfoGain: 衡量特征和目标变量之间的互信息\n")
    f.write(f"- Gain Ratio: 信息增益与分裂信息的比值，减少对多值特征的偏好\n")

print(f"统计信息保存: {stats_path}")

# 5. 保存处理后的数据为CSV格式
csv_path1 = os.path.join(output_dir, 'iris_reduced_InfoGain.csv')
csv_path2 = os.path.join(output_dir, 'iris_reduced_GainRatio.csv')

# 保存InfoGain结果
df_reduced1 = pd.DataFrame(X_reduced1, columns=selected_cols1)
df_reduced1['class'] = df['class']
df_reduced1.to_csv(csv_path1, index=False)

# 保存GainRatio结果
df_reduced2 = pd.DataFrame(X_reduced2, columns=selected_cols2)
df_reduced2['class'] = df['class']
df_reduced2.to_csv(csv_path2, index=False)

print(f"CSV格式保存: {csv_path1}, {csv_path2}")

print("\n" + "=" * 50)
print("=== 特征选择完成 ===")
print(f"输出目录: {output_dir}")
print(f"InfoGain结果: iris_reduced_InfoGain.arff, iris_reduced_InfoGain.csv")
print(f"GainRatio结果: iris_reduced_GainRatio.arff, iris_reduced_GainRatio.csv")
print(f"可视化图表: iris_feature_scores.png, iris_InfoGain_scatter.png, iris_GainRatio_scatter.png")
print(f"统计信息: feature_selection_stats.txt")
print("=" * 50)