"""Reproduces Sheet 3 Hands-On Code Walkthrough examples using NumPy."""
import numpy as np


def run_walkthrough() -> None:
    # 1. Lesson snippet
    x = np.array([2, 4, 6])
    print("=== 1. Lesson Walkthrough ===")
    print("Mean:", x.mean(), "Population Variance:", x.var())
    print("Dot product [2,3].[4,5]:", np.dot([2, 3], [4, 5]))
    print("Correlation(x, 2x):", np.corrcoef(x, x * 2)[0, 1])

    w = 3.0
    print("Gradient descent on L(w) = w^2 (rate=0.1):")
    for step in range(5):
        w -= 0.1 * 2 * w
        print(f"  step={step}: w={round(w, 3)}, loss={round(w * w, 3)}")

    # 2. Statistics workshop snippet
    hours = np.array([1, 2, 3, 4, 5], dtype=float)
    scores = np.array([40, 52, 63, 72, 88], dtype=float)
    print("\n=== 2. Statistics Workshop ===")
    print("Mean:", hours.mean())
    print("Median:", np.median(hours))
    print("Population variance (ddof=0):", hours.var())
    print("Sample variance (ddof=1):", hours.var(ddof=1))
    print("Population covariance (ddof=0):", np.cov(hours, scores, ddof=0)[0, 1])
    print("Correlation:", round(float(np.corrcoef(hours, scores)[0, 1]), 6))

    with_outlier = hours.copy()
    with_outlier[-1] = 25
    print("Outlier mean:", with_outlier.mean())
    print("Outlier median:", np.median(with_outlier))

    # 3. Single-weight linear regression gradient descent
    x_reg = np.array([1.0, 2.0, 3.0])
    y_reg = np.array([2.0, 4.0, 6.0])
    w_reg = 0.0
    rate = 0.05
    print("\n=== 3. Learn One Weight (y = 2x, rate=0.05) ===")
    for step in range(12):
        residual = w_reg * x_reg - y_reg
        loss = np.mean(residual ** 2)
        gradient = 2 * np.mean(x_reg * residual)
        print(f"  step={step:02d}: w={w_reg:.4f}, loss={loss:.4f}")
        w_reg -= rate * gradient
    print("Learned weight:", round(float(w_reg), 4))


if __name__ == "__main__":
    run_walkthrough()
