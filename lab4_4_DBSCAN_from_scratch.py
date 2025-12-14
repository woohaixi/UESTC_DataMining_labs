import numpy as np
import matplotlib.pyplot as plt
import os
from collections import Counter


class DBSCAN:
    def __init__(self, eps=0.5, min_pts=5):
        self.eps = eps
        self.min_pts = min_pts
        self.data_set = None
        self.labels = None
        self.cluster_labels = None
        self.dim = 0
        self.n_clusters = 0

    def load_dataset(self, file_path):
        """加载 Iris 数据集"""
        print("=" * 60)
        print("开始加载 Iris 数据集...")
        data = []
        labels = []
        reading_data = False

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"数据集文件未找到: {file_path}")

        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('%'):
                    continue
                if line.upper() == '@DATA':
                    reading_data = True
                    continue
                if reading_data:
                    parts = line.split(',')
                    if len(parts) == 5:
                        features = [float(x) for x in parts[:4]]
                        data.append(features)
                        labels.append(parts[4])

        self.data_set = np.array(data)
        self.labels = np.array(labels)
        self.dim = self.data_set.shape[1]

        print("   数据加载完成")
        print(f"  样本数量: {len(self.data_set)}")

        return True

    def _euclidean_dist(self, a, b):
        """计算欧氏距离"""
        return np.sqrt(np.sum((a - b) ** 2))

    def _region_query(self, point_idx):
        """返回点 point_idx 的 eps 邻域内的所有点索引"""
        point = self.data_set[point_idx]
        neighbors = []
        for i, other in enumerate(self.data_set):
            if i != point_idx and self._euclidean_dist(point, other) <= self.eps:
                neighbors.append(i)
        return neighbors

    def _expand_cluster(self, point_idx, neighbors, cluster_id):
        """扩展簇"""
        self.cluster_labels[point_idx] = cluster_id
        i = 0
        while i < len(neighbors):
            nb_idx = neighbors[i]

            if self.cluster_labels[nb_idx] == -1:
                self.cluster_labels[nb_idx] = cluster_id
            elif self.cluster_labels[nb_idx] == 0:
                self.cluster_labels[nb_idx] = cluster_id
                new_neighbors = self._region_query(nb_idx)
                if len(new_neighbors) >= self.min_pts:
                    neighbors.extend(new_neighbors)
            i += 1

    def fit(self):
        """执行 DBSCAN 聚类"""
        print("\n" + "=" * 60)
        print(f"开始 DBSCAN 聚类")
        print(f"参数: eps = {self.eps}, min_pts = {self.min_pts}")

        n_samples = len(self.data_set)
        self.cluster_labels = np.zeros(n_samples, dtype=int)
        cluster_id = 0

        for i in range(n_samples):
            if self.cluster_labels[i] != 0:
                continue

            neighbors = self._region_query(i)

            if len(neighbors) < self.min_pts:
                self.cluster_labels[i] = -1
            else:
                cluster_id += 1
                self._expand_cluster(i, neighbors, cluster_id)

        self.n_clusters = cluster_id
        noise_count = np.sum(self.cluster_labels == -1)

        print(f"  聚类完成！")
        print(f"  发现簇数量: {self.n_clusters}")
        print(f"  噪声点数量: {noise_count} ({noise_count / n_samples * 100:.1f}%)")

        # 统计每个簇的大小
        unique, counts = np.unique(self.cluster_labels[self.cluster_labels > 0], return_counts=True)
        print("\n各簇样本数量:")
        for cid, cnt in zip(unique, counts):
            print(f"  簇 {cid}: {cnt} 个样本")
        if noise_count > 0:
            print(f"  噪声点: {noise_count} 个样本")

    def compare_with_true_labels(self):
        """对比聚类结果与真实标签"""
        print("\n" + "=" * 60)
        print("DBSCAN 聚类结果 vs 真实标签")

        for cluster_id in range(1, self.n_clusters + 1):
            mask = self.cluster_labels == cluster_id
            true_labels_in_cluster = self.labels[mask]
            if len(true_labels_in_cluster) == 0:
                continue
            counter = Counter(true_labels_in_cluster)
            print(f"\n簇 {cluster_id} ({len(true_labels_in_cluster)} 个样本):")
            for label, count in counter.most_common():
                pct = count / len(true_labels_in_cluster) * 100
                print(f"  {label}: {count} 个 ({pct:.1f}%)")

        # 噪声点的真实标签分布
        noise_mask = self.cluster_labels == -1
        if np.any(noise_mask):
            noise_labels = self.labels[noise_mask]
            counter = Counter(noise_labels)
            print(f"\n噪声点 ({len(noise_labels)} 个样本) 的真实类别分布:")
            for label, count in counter.most_common():
                pct = count / len(noise_labels) * 100
                print(f"  {label}: {count} 个 ({pct:.1f}%)")

    def visualize_2d(self, save_path=None):
        """2D 可视化 - 改进的颜色方案"""
        print("\n" + "=" * 60)
        print("生成 2D 可视化图...")

        # 改进的颜色方案 - 高对比度，易于区分
        colors = [
            '#E74C3C',  # 红色 - 簇1
            '#3498DB',  # 蓝色 - 簇2
            '#2ECC71',  # 绿色 - 簇3
            '#F39C12',  # 橙色 - 簇4
            '#9B59B6',  # 紫色 - 簇5
            '#1ABC9C',  # 青色 - 簇6
            '#E67E22',  # 胡萝卜色 - 簇7
        ]

        # 不同的标记形状
        markers = ['o', 's', '^', 'D', 'v', '<', '>']

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

        # 为噪声点单独处理
        noise_mask = self.cluster_labels == -1

        # 花萼特征图
        if np.any(noise_mask):
            ax1.scatter(self.data_set[noise_mask, 0], self.data_set[noise_mask, 1],
                        c='#7F8C8D', marker='x', s=70, alpha=0.7,
                        label=f'Noise ({np.sum(noise_mask)} points)', linewidths=1.5)

        for cid in range(1, self.n_clusters + 1):
            mask = self.cluster_labels == cid
            if np.sum(mask) > 0:
                ax1.scatter(self.data_set[mask, 0], self.data_set[mask, 1],
                            c=colors[(cid - 1) % len(colors)],
                            marker=markers[(cid - 1) % len(markers)],
                            s=80, label=f'Cluster {cid} ({np.sum(mask)} points)',
                            alpha=0.85, edgecolors='black', linewidth=0.8)

        ax1.set_xlabel('Sepal Length (cm)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Sepal Width (cm)', fontsize=12, fontweight='bold')
        ax1.set_title('DBSCAN Clustering - Sepal Features', fontsize=14, fontweight='bold', pad=15)
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.set_facecolor('#f8f9fa')

        # 花瓣特征图
        if np.any(noise_mask):
            ax2.scatter(self.data_set[noise_mask, 2], self.data_set[noise_mask, 3],
                        c='#7F8C8D', marker='x', s=70, alpha=0.7,
                        label=f'Noise ({np.sum(noise_mask)} points)', linewidths=1.5)

        for cid in range(1, self.n_clusters + 1):
            mask = self.cluster_labels == cid
            if np.sum(mask) > 0:
                ax2.scatter(self.data_set[mask, 2], self.data_set[mask, 3],
                            c=colors[(cid - 1) % len(colors)],
                            marker=markers[(cid - 1) % len(markers)],
                            s=80, label=f'Cluster {cid} ({np.sum(mask)} points)',
                            alpha=0.85, edgecolors='black', linewidth=0.8)

        ax2.set_xlabel('Petal Length (cm)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Petal Width (cm)', fontsize=12, fontweight='bold')
        ax2.set_title('DBSCAN Clustering - Petal Features', fontsize=14, fontweight='bold', pad=15)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.set_facecolor('#f8f9fa')

        plt.suptitle(
            f'DBSCAN Clustering Results (eps={self.eps}, min_pts={self.min_pts}, {self.n_clusters} clusters found)',
            fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"2D 图已保存至: {save_path}")
        plt.show()

    def visualize_3d(self, save_path=None):
        """3D 可视化 - 改进的颜色方案"""
        print("\n" + "=" * 60)
        print("生成 3D 可视化图...")

        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        # 改进的颜色方案
        colors = [
            '#E74C3C',  # 红色
            '#3498DB',  # 蓝色
            '#2ECC71',  # 绿色
            '#F39C12',  # 橙色
            '#9B59B6',  # 紫色
            '#1ABC9C',  # 青色
        ]

        markers = ['o', 's', '^', 'D', 'v', '<']

        # 噪声点 - 更明显的显示
        noise_mask = self.cluster_labels == -1
        if np.any(noise_mask):
            ax.scatter(self.data_set[noise_mask, 0],
                       self.data_set[noise_mask, 1],
                       self.data_set[noise_mask, 2],
                       c='#95A5A6', marker='X', s=100, alpha=0.8,
                       label=f'Noise ({np.sum(noise_mask)} points)',
                       linewidths=2, depthshade=True)

        # 各个簇 - 使用不同的颜色和标记
        for cid in range(1, self.n_clusters + 1):
            mask = self.cluster_labels == cid
            if np.sum(mask) > 0:
                ax.scatter(self.data_set[mask, 0],
                           self.data_set[mask, 1],
                           self.data_set[mask, 2],
                           c=colors[(cid - 1) % len(colors)],
                           marker=markers[(cid - 1) % len(markers)],
                           s=90, label=f'Cluster {cid} ({np.sum(mask)} points)',
                           alpha=0.9, edgecolors='black', linewidth=0.8,
                           depthshade=True)

        ax.set_xlabel('Sepal Length (cm)', fontsize=12, fontweight='bold', labelpad=12)
        ax.set_ylabel('Sepal Width (cm)', fontsize=12, fontweight='bold', labelpad=12)
        ax.set_zlabel('Petal Length (cm)', fontsize=12, fontweight='bold', labelpad=12)

        ax.set_title(f'DBSCAN 3D Visualization\n(eps={self.eps}, min_pts={self.min_pts}, {self.n_clusters} clusters)',
                     fontsize=15, fontweight='bold', pad=25)

        ax.legend(bbox_to_anchor=(1.15, 0.9), loc='upper left', fontsize=11)
        ax.view_init(elev=25, azim=45)

        # 添加网格和背景色
        ax.grid(True, alpha=0.4, linestyle='--')
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

        # 设置背景色
        ax.xaxis.pane.set_edgecolor('white')
        ax.yaxis.pane.set_edgecolor('white')
        ax.zaxis.pane.set_edgecolor('white')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"3D 图已保存至: {save_path}")
        plt.show()


def main():
    print("DBSCAN 聚类算法实验 - Iris 数据集")
    print("=" * 60)

    best_eps, best_min_pts = 0.4, 5

    print(f"\n使用优化参数: eps={best_eps}, min_pts={best_min_pts}")

    dbscan = DBSCAN(eps=best_eps, min_pts=best_min_pts)
    dbscan.load_dataset("input/iris.arff")
    dbscan.fit()
    dbscan.compare_with_true_labels()
    dbscan.visualize_2d("output/lab4_4/dbscan_2d.png")
    dbscan.visualize_3d("output/lab4_4/dbscan_3d.png")

    print("\n" + "=" * 60)
    print("DBSCAN 实验完成！")


if __name__ == "__main__":
    main()