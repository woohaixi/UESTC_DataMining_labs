import numpy as np
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import os


def demo_perceptron():
    """感知机示例"""
    print("=" * 60)
    print("感知机神经网络示例")
    print("=" * 60)

    # 创建简单的线性可分数据
    X = np.array([
        [2, 3], [1, 1], [2, 1], [3, 2],  # 类别 0
        [6, 5], [7, 7], [8, 6], [9, 8]  # 类别 1
    ])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    print("训练数据:")
    for i in range(len(X)):
        print(f"  Sample {i + 1}: Features={X[i]}, Label={y[i]}")

    # 创建并训练感知机
    perceptron = Perceptron(max_iter=1000, eta0=0.1, random_state=42)
    perceptron.fit(X, y)

    print(f"\nPerceptron trained!")
    print(f"Weights: {perceptron.coef_}")
    print(f"Bias: {perceptron.intercept_}")
    print(f"Iterations: {perceptron.n_iter_}")

    # 可视化
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    # Plot training data
    plt.scatter(X[y == 0, 0], X[y == 0, 1], c='blue', label='Class 0', s=50)
    plt.scatter(X[y == 1, 0], X[y == 1, 1], c='red', label='Class 1', s=50)

    # Plot decision boundary
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                         np.arange(y_min, y_max, 0.1))
    Z = perceptron.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)

    plt.xlabel('Feature x1')
    plt.ylabel('Feature x2')
    plt.title('Perceptron Decision Boundary')
    plt.legend()
    plt.grid(True, alpha=0.3)

    return perceptron


def demo_bp_neural_network():
    """BP神经网络示例"""
    print("\n" + "=" * 60)
    print("BP神经网络示例")
    print("=" * 60)

    # XOR problem data
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    y = np.array([0, 1, 1, 0])  # XOR output

    print("XOR Training Data:")
    for i in range(len(X)):
        print(f"  Input: {X[i]} -> Output: {y[i]}")

    # Create BP neural network
    mlp = MLPClassifier(
        hidden_layer_sizes=(4,),
        activation='relu',
        solver='adam',
        alpha=0.01,
        learning_rate_init=0.1,
        max_iter=2000,
        random_state=42,
        verbose=False
    )

    print("\nTraining BP Neural Network...")
    mlp.fit(X, y)

    print(f"Training completed!")
    print(f"Iterations: {mlp.n_iter_}")
    print(f"Final loss: {mlp.loss_:.6f}")

    # Visualization
    plt.subplot(1, 2, 2)

    # Plot training data
    plt.scatter(X[y == 0, 0], X[y == 0, 1], c='blue', label='Output 0', s=100, marker='s')
    plt.scatter(X[y == 1, 0], X[y == 1, 1], c='red', label='Output 1', s=100, marker='^')

    # Plot decision boundary
    x_min, x_max = -0.5, 1.5
    y_min, y_max = -0.5, 1.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                         np.arange(y_min, y_max, 0.01))
    Z = mlp.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)

    plt.xlabel('Input x1')
    plt.ylabel('Input x2')
    plt.title('BP Network - XOR Problem')
    plt.legend()
    plt.grid(True, alpha=0.3)

    return mlp


def demo_multiclass_classification():
    """多分类问题示例"""
    print("\n" + "=" * 60)
    print("多分类BP神经网络示例")
    print("=" * 60)

    # Create multi-class data
    np.random.seed(42)
    n_samples = 100

    X1 = np.random.randn(n_samples, 2) + [2, 2]  # Class 0
    X2 = np.random.randn(n_samples, 2) + [-2, -2]  # Class 1
    X3 = np.random.randn(n_samples, 2) + [2, -2]  # Class 2

    X = np.vstack([X1, X2, X3])
    y = np.hstack([np.zeros(n_samples), np.ones(n_samples), 2 * np.ones(n_samples)])

    print(f"Multi-class Data Created:")
    print(f"  Class 0: {n_samples} samples")
    print(f"  Class 1: {n_samples} samples")
    print(f"  Class 2: {n_samples} samples")

    # Create BP neural network for multi-class
    mlp_multiclass = MLPClassifier(
        hidden_layer_sizes=(10, 5),
        activation='relu',
        solver='adam',
        max_iter=1000,
        random_state=42
    )

    print("\nTraining Multi-class BP Network...")
    mlp_multiclass.fit(X, y)

    print(f"Training completed!")
    print(f"Iterations: {mlp_multiclass.n_iter_}")
    print(f"Final loss: {mlp_multiclass.loss_:.6f}")

    # Visualization
    plt.figure(figsize=(8, 6))

    # Plot decision boundary
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                         np.arange(y_min, y_max, 0.1))
    Z = mlp_multiclass.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.viridis)

    # Plot data points
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.viridis,
                          edgecolors='black', s=50)

    plt.xlabel('Feature x1')
    plt.ylabel('Feature x2')
    plt.title('BP Network - Multi-class Classification')
    plt.colorbar(scatter, label='Class')
    plt.grid(True, alpha=0.3)

    return mlp_multiclass


def save_plots():
    """保存所有图片到output/lab3_3文件夹"""
    output_dir = 'output/lab3_3'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 保存感知机和BP神经网络的组合图
    plt.figure(figsize=(15, 5))

    # 感知机部分
    X_perceptron = np.array([[2, 3], [1, 1], [2, 1], [3, 2], [6, 5], [7, 7], [8, 6], [9, 8]])
    y_perceptron = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    perceptron = Perceptron(max_iter=1000, eta0=0.1, random_state=42)
    perceptron.fit(X_perceptron, y_perceptron)

    plt.subplot(1, 2, 1)
    plt.scatter(X_perceptron[y_perceptron == 0, 0], X_perceptron[y_perceptron == 0, 1], c='blue', label='Class 0', s=50)
    plt.scatter(X_perceptron[y_perceptron == 1, 0], X_perceptron[y_perceptron == 1, 1], c='red', label='Class 1', s=50)

    x_min, x_max = X_perceptron[:, 0].min() - 1, X_perceptron[:, 0].max() + 1
    y_min, y_max = X_perceptron[:, 1].min() - 1, X_perceptron[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))
    Z = perceptron.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    plt.xlabel('Feature x1')
    plt.ylabel('Feature x2')
    plt.title('Perceptron Decision Boundary')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # BP神经网络部分
    X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_xor = np.array([0, 1, 1, 0])
    mlp = MLPClassifier(hidden_layer_sizes=(4,), activation='relu', max_iter=2000, random_state=42)
    mlp.fit(X_xor, y_xor)

    plt.subplot(1, 2, 2)
    plt.scatter(X_xor[y_xor == 0, 0], X_xor[y_xor == 0, 1], c='blue', label='Output 0', s=100, marker='s')
    plt.scatter(X_xor[y_xor == 1, 0], X_xor[y_xor == 1, 1], c='red', label='Output 1', s=100, marker='^')

    x_min, x_max = -0.5, 1.5
    y_min, y_max = -0.5, 1.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01), np.arange(y_min, y_max, 0.01))
    Z = mlp.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    plt.xlabel('Input x1')
    plt.ylabel('Input x2')
    plt.title('BP Network - XOR Problem')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'perceptron_and_bp_network.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 保存多分类图
    np.random.seed(42)
    n_samples = 100
    X1 = np.random.randn(n_samples, 2) + [2, 2]
    X2 = np.random.randn(n_samples, 2) + [-2, -2]
    X3 = np.random.randn(n_samples, 2) + [2, -2]
    X_multiclass = np.vstack([X1, X2, X3])
    y_multiclass = np.hstack([np.zeros(n_samples), np.ones(n_samples), 2 * np.ones(n_samples)])

    mlp_multiclass = MLPClassifier(hidden_layer_sizes=(10, 5), activation='relu', max_iter=1000, random_state=42)
    mlp_multiclass.fit(X_multiclass, y_multiclass)

    plt.figure(figsize=(8, 6))
    x_min, x_max = X_multiclass[:, 0].min() - 1, X_multiclass[:, 0].max() + 1
    y_min, y_max = X_multiclass[:, 1].min() - 1, X_multiclass[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))
    Z = mlp_multiclass.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.viridis)
    scatter = plt.scatter(X_multiclass[:, 0], X_multiclass[:, 1], c=y_multiclass, cmap=plt.cm.viridis,
                          edgecolors='black', s=50)
    plt.xlabel('Feature x1')
    plt.ylabel('Feature x2')
    plt.title('BP Network - Multi-class Classification')
    plt.colorbar(scatter, label='Class')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'multiclass_bp_network.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"所有图片已保存到 {output_dir} 目录")
    print(f"- perceptron_and_bp_network.png: 感知机和BP神经网络对比图")
    print(f"- multiclass_bp_network.png: 多分类BP神经网络图")


def main():
    """主函数"""
    print("Artificial Neural Network Examples")
    print("Using scikit-learn for Perceptron and BP Networks")

    # 创建并显示图形
    plt.figure(figsize=(15, 5))

    # 1. Perceptron example
    perceptron_model = demo_perceptron()

    # 2. BP neural network example
    bp_model = demo_bp_neural_network()

    plt.tight_layout()
    plt.show()

    # 3. Multi-class example
    multiclass_model = demo_multiclass_classification()
    plt.show()

    # 4. 保存所有图片
    save_plots()

    print("\n" + "=" * 60)
    print("All Neural Network Examples Completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()