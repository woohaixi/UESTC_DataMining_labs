import numpy as np
import matplotlib.pyplot as plt

class Kmeans:
    def __init__(self, cluster_num):
        self.cluster_num = cluster_num
        self.data_set = []
        self.dim = 0

    def load_dataset(self, file_path):
        """加载Iris数据集"""
        print("=" * 50)
        print("开始加载数据集...")
        data = []
        labels = []
        reading_data = False

        with open(file_path, 'r') as file:
            for line in file:
                line = line.strip()

                # 跳过注释和空行
                if line.startswith('%') or not line:
                    continue

                # 检测数据开始
                if line.upper() == '@DATA':
                    reading_data = True
                    print("找到数据开始标记 @DATA")
                    continue

                if reading_data:
                    # 处理数据行
                    parts = line.split(',')
                    if len(parts) == 5:  # 4个特征 + 1个标签
                        # 提取前4个数值特征
                        features = [float(x) for x in parts[:4]]
                        data.append(features)
                        labels.append(parts[4])

        self.data_set = np.array(data)
        self.labels = np.array(labels)
        self.dim = self.data_set.shape[1]

        print("✓ 数据加载完成")
        print(f"  样本数量: {len(self.data_set)}")
        print(f"  特征维度: {self.dim}")
        print(f"  特征名称: ['sepal length', 'sepal width', 'petal length', 'petal width']")

        # 显示数据统计信息
        print("\n数据统计信息:")
        feature_names = ['sepal length', 'sepal width', 'petal length', 'petal width']
        for i in range(self.dim):
            feature_data = self.data_set[:, i]
            print(f"  {feature_names[i]}: min={np.min(feature_data):.1f}, max={np.max(feature_data):.1f}, "
                  f"mean={np.mean(feature_data):.2f}, std={np.std(feature_data):.2f}")

        # 显示类别分布
        unique_labels, label_counts = np.unique(labels, return_counts=True)
        print("\n真实类别分布:")
        for label, count in zip(unique_labels, label_counts):
            print(f"  {label}: {count} 个样本")

    def get_dist(self, point1, point2):
        """计算欧几里得距离"""
        return np.sqrt(np.sum((point1 - point2) ** 2))

    def cluster(self, max_iterations=100):
        """K-means聚类算法"""
        print("\n" + "=" * 50)
        print("开始K-means聚类...")
        print(f"聚类数量: {self.cluster_num}")
        print(f"最大迭代次数: {max_iterations}")

        # 随机初始化聚类中心
        np.random.seed(42)  # 设置随机种子以便结果可重现
        indices = np.random.choice(len(self.data_set), self.cluster_num, replace=False)
        cluster_means = self.data_set[indices].copy()

        print("\n初始聚类中心 (随机选择):")
        feature_names = ['sepal length', 'sepal width', 'petal length', 'petal width']
        for i, center in enumerate(cluster_means):
            print(f"  簇{i}: [{', '.join(f'{x:.1f}' for x in center)}]")

        is_continue = True
        iteration = 0

        print("\n开始迭代过程:")

        while is_continue and iteration < max_iterations:
            is_continue = False
            iteration += 1

            # 初始化下一轮聚类中心和数据计数
            next_cluster_means = np.zeros((self.cluster_num, self.dim))
            cluster_data_num = np.zeros(self.cluster_num)

            # 为每个数据点分配最近的簇
            cluster_assignments = []
            total_distance = 0

            for point in self.data_set:
                min_dist = float('inf')
                cluster_idx = -1

                for i, center in enumerate(cluster_means):
                    distance = self.get_dist(point, center)
                    if distance < min_dist:
                        min_dist = distance
                        cluster_idx = i

                cluster_assignments.append(cluster_idx)
                cluster_data_num[cluster_idx] += 1
                next_cluster_means[cluster_idx] += point
                total_distance += min_dist

            # 更新聚类中心
            max_move_distance = 0
            for i in range(self.cluster_num):
                if cluster_data_num[i] != 0:
                    new_center = next_cluster_means[i] / cluster_data_num[i]
                    move_distance = self.get_dist(new_center, cluster_means[i])
                    max_move_distance = max(max_move_distance, move_distance)
                    next_cluster_means[i] = new_center
                else:
                    # 如果某个簇没有数据点，随机重新初始化
                    next_cluster_means[i] = np.random.random(self.dim) * 10
                    print(f"  警告: 簇{i}没有分配到数据点，已重新初始化")

            # 检查是否收敛
            for i in range(self.cluster_num):
                if self.get_dist(next_cluster_means[i], cluster_means[i]) > 1e-6:
                    is_continue = True
                    break

            cluster_means = next_cluster_means.copy()
            self.cluster_assignments = np.array(cluster_assignments)
            self.cluster_means = cluster_means.copy()

            # 详细输出迭代信息
            print(f"\n迭代 {iteration}:")
            print(f"  总距离: {total_distance:.4f}")
            print(f"  最大中心移动距离: {max_move_distance:.6f}")
            print(f"  各簇数据点数量: {[int(x) for x in cluster_data_num]}")

            if not is_continue:
                print(f"  ✓ 算法已收敛!")

        print("\n" + "=" * 50)
        print("聚类完成!")
        print(f"总迭代次数: {iteration}")

        print("\n最终聚类中心:")
        for i, center in enumerate(cluster_means):
            print(f"  簇{i}: [{', '.join(f'{x:.4f}' for x in center)}]")

        # 统计每个簇的数据点数量
        unique, counts = np.unique(self.cluster_assignments, return_counts=True)
        print("\n聚类结果分布:")
        for cluster_id, count in zip(unique, counts):
            percentage = (count / len(self.data_set)) * 100
            print(f"  簇{cluster_id}: {count} 个数据点 ({percentage:.1f}%)")

    def compare_with_true_labels(self):
        """比较聚类结果与真实标签"""
        if not hasattr(self, 'cluster_assignments'):
            print("请先执行聚类操作")
            return

        print("\n" + "=" * 50)
        print("聚类结果与真实标签对比:")

        # 创建混淆矩阵
        from collections import defaultdict
        cluster_to_true_label = defaultdict(list)

        for i, (cluster, true_label) in enumerate(zip(self.cluster_assignments, self.labels)):
            cluster_to_true_label[cluster].append(true_label)

        print("\n各簇的真实类别组成:")
        for cluster_id in range(self.cluster_num):
            labels_in_cluster = cluster_to_true_label[cluster_id]
            unique, counts = np.unique(labels_in_cluster, return_counts=True)
            print(f"\n簇{cluster_id} ({len(labels_in_cluster)}个样本):")
            for label, count in zip(unique, counts):
                percentage = (count / len(labels_in_cluster)) * 100
                print(f"  {label}: {count}个 ({percentage:.1f}%)")

    def visualize_3d(self, save_path=None):
        """3D可视化聚类结果"""
        if not hasattr(self, 'cluster_assignments'):
            print("请先执行聚类操作")
            return

        print("\n" + "=" * 50)
        print("生成3D可视化图表...")

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
        markers = ['o', 's', '^', 'D', 'v', '<']

        for i in range(self.cluster_num):
            mask = self.cluster_assignments == i
            ax.scatter(self.data_set[mask, 0],  # sepal length
                       self.data_set[mask, 1],  # sepal width
                       self.data_set[mask, 2],  # petal length
                       c=colors[i % len(colors)],
                       marker=markers[i % len(markers)],
                       s=60,
                       label=f'Cluster {i}',
                       alpha=0.8,
                       edgecolors='w',
                       linewidths=0.5)

        # 绘制聚类中心
        ax.scatter(self.cluster_means[:, 0],
                   self.cluster_means[:, 1],
                   self.cluster_means[:, 2],
                   c='black',
                   marker='X',
                   s=300,
                   label='Cluster Centers',
                   edgecolors='gold',
                   linewidths=2)

        ax.set_xlabel('Sepal Length (cm)', fontsize=12, labelpad=10)
        ax.set_ylabel('Sepal Width (cm)', fontsize=12, labelpad=10)
        ax.set_zlabel('Petal Length (cm)', fontsize=12, labelpad=10)
        ax.set_title('K-means Clustering Results - 3D Visualization\n(Iris Dataset)',
                     fontsize=14, pad=20)

        ax.legend(fontsize=10, loc='upper left')

        # 设置视角
        ax.view_init(elev=20, azim=45)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 3D可视化结果已保存至: {save_path}")

        plt.show()

    def visualize_2d(self, save_path=None):
        """2D可视化聚类结果"""
        if not hasattr(self, 'cluster_assignments'):
            print("请先执行聚类操作")
            return

        print("\n" + "=" * 50)
        print("生成2D可视化图表...")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
        markers = ['o', 's', '^', 'D', 'v', '<']

        # 第一个子图：花萼特征
        for i in range(self.cluster_num):
            mask = self.cluster_assignments == i
            ax1.scatter(self.data_set[mask, 0],  # sepal length
                        self.data_set[mask, 1],  # sepal width
                        c=colors[i % len(colors)],
                        marker=markers[i % len(markers)],
                        s=50,
                        label=f'Cluster {i}',
                        alpha=0.8,
                        edgecolors='w',
                        linewidths=0.5)

        # 绘制聚类中心
        ax1.scatter(self.cluster_means[:, 0],
                    self.cluster_means[:, 1],
                    c='black',
                    marker='X',
                    s=200,
                    label='Cluster Centers',
                    edgecolors='gold',
                    linewidths=2)

        ax1.set_xlabel('Sepal Length (cm)', fontsize=12)
        ax1.set_ylabel('Sepal Width (cm)', fontsize=12)
        ax1.set_title('Sepal Features Clustering', fontsize=13)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        # 第二个子图：花瓣特征
        for i in range(self.cluster_num):
            mask = self.cluster_assignments == i
            ax2.scatter(self.data_set[mask, 2],  # petal length
                        self.data_set[mask, 3],  # petal width
                        c=colors[i % len(colors)],
                        marker=markers[i % len(markers)],
                        s=50,
                        label=f'Cluster {i}',
                        alpha=0.8,
                        edgecolors='w',
                        linewidths=0.5)

        # 绘制聚类中心
        ax2.scatter(self.cluster_means[:, 2],
                    self.cluster_means[:, 3],
                    c='black',
                    marker='X',
                    s=200,
                    label='Cluster Centers',
                    edgecolors='gold',
                    linewidths=2)

        ax2.set_xlabel('Petal Length (cm)', fontsize=12)
        ax2.set_ylabel('Petal Width (cm)', fontsize=12)
        ax2.set_title('Petal Features Clustering', fontsize=13)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)

        plt.suptitle('K-means Clustering Results - 2D Visualization', fontsize=16)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 2D可视化结果已保存至: {save_path}")

        plt.show()

    def evaluate(self):
        """详细的聚类评估"""
        if not hasattr(self, 'cluster_assignments'):
            print("请先执行聚类操作")
            return

        print("\n" + "=" * 50)
        print("聚类质量评估:")

        # 计算簇内距离平方和 (WCSS)
        wcss = 0
        cluster_distances = []

        for i in range(self.cluster_num):
            mask = self.cluster_assignments == i
            if np.sum(mask) > 0:
                cluster_points = self.data_set[mask]
                distances = np.sqrt(np.sum((cluster_points - self.cluster_means[i]) ** 2, axis=1))
                cluster_wcss = np.sum(distances ** 2)
                wcss += cluster_wcss
                avg_distance = np.mean(distances)
                cluster_distances.append(avg_distance)

                print(f"\n簇{i}评估:")
                print(f"  数据点数量: {np.sum(mask)}")
                print(f"  平均距离: {avg_distance:.4f}")
                print(f"  最大距离: {np.max(distances):.4f}")
                print(f"  距离标准差: {np.std(distances):.4f}")

        print(f"\n总体评估:")
        print(f"  簇内距离平方和 (WCSS): {wcss:.4f}")
        print(f"  平均簇内距离: {np.mean(cluster_distances):.4f}")


def main():
    """主函数"""
    print("K-means聚类算法实验")
    print("数据集: Iris Plants Database")
    print("=" * 50)

    # 创建K-means实例
    kmeans = Kmeans(3)

    # 加载数据集
    kmeans.load_dataset("input/iris.arff")

    # 执行聚类
    kmeans.cluster()

    # 比较聚类结果与真实标签
    kmeans.compare_with_true_labels()

    # 评估聚类结果
    kmeans.evaluate()

    # 分别显示2D和3D可视化
    kmeans.visualize_2d("output/lab4_2/cluster_2d.png")
    kmeans.visualize_3d("output/lab4_2/cluster_3d.png")

    print("\n" + "=" * 50)
    print("实验完成!")


if __name__ == "__main__":
    main()