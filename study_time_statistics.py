"""Independent Lab: Study-time Statistics, Outlier Sensitivity, and Gradient Descent."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def summarize_vector(values: np.ndarray) -> dict:
    """Compute descriptive statistics under both population (ddof=0) and sample (ddof=1) conventions."""
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        raise ValueError("At least two observations are required to compute sample variance.")
    if np.isnan(arr).any():
        raise ValueError("Input contains missing values (NaN); clean data before computing statistics.")

    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "pop_variance_ddof0": round(float(np.var(arr, ddof=0)), 4),
        "sample_variance_ddof1": round(float(np.var(arr, ddof=1)), 4),
        "pop_std_ddof0": round(float(np.std(arr, ddof=0)), 4),
        "sample_std_ddof1": round(float(np.std(arr, ddof=1)), 4),
    }


def analyze_paired_vectors(x: np.ndarray, y: np.ndarray) -> dict:
    """Compute dot product, covariance, and Pearson correlation with zero-variance guard."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != y_arr.shape or x_arr.ndim != 1:
        raise ValueError("Inputs must be 1D vectors of matching length.")
    if x_arr.size < 2:
        raise ValueError("At least two paired observations are required.")

    dot_prod = round(float(np.dot(x_arr, y_arr)), 4)
    pop_cov = round(float(np.cov(x_arr, y_arr, ddof=0)[0, 1]), 4)
    sample_cov = round(float(np.cov(x_arr, y_arr, ddof=1)[0, 1]), 4)

    x_std = float(np.std(x_arr, ddof=0))
    y_std = float(np.std(y_arr, ddof=0))
    if np.isclose(x_std, 0.0) or np.isclose(y_std, 0.0):
        raise ValueError(
            "Pearson correlation is undefined when at least one vector is constant (zero standard deviation)."
        )

    corr = round(float(np.corrcoef(x_arr, y_arr)[0, 1]), 6)
    return {
        "dot_product": dot_prod,
        "pop_covariance_ddof0": pop_cov,
        "sample_covariance_ddof1": sample_cov,
        "pearson_correlation": corr,
    }


def run_gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float,
    steps: int = 15,
    initial_w: float = 0.0,
) -> tuple[list[float], list[float]]:
    """Minimize MSE L(w) = mean((w*x - y)^2) using batch gradient descent."""
    if learning_rate <= 0:
        raise ValueError("Learning rate must be strictly positive.")
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w = float(initial_w)

    w_history = []
    loss_history = []
    for _ in range(steps):
        residual = w * x_arr - y_arr
        loss = float(np.mean(residual ** 2))
        gradient = float(2.0 * np.mean(x_arr * residual))
        w_history.append(round(w, 6))
        loss_history.append(round(loss, 6))
        w -= learning_rate * gradient

    return w_history, loss_history


def plot_loss_curves(
    loss_curves: dict[float, list[float]],
    output_path: str = "loss_vs_iteration.png",
) -> None:
    """Plot MSE loss vs. iteration across learning rates and save PNG."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    colors = ["#2b5c8f", "#2a9d8f", "#e76f51"]
    markers = ["o", "s", "^"]

    for idx, (lr, losses) in enumerate(loss_curves.items()):
        iterations = list(range(len(losses)))
        ax.plot(
            iterations,
            losses,
            label=f"rate = {lr}",
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            linewidth=2,
            markersize=4,
        )

    ax.set_title("Gradient Descent Loss vs. Iteration (Study-Time Linear Fit)", fontsize=12, pad=12)
    ax.set_xlabel("Iteration (Step)", fontsize=10)
    ax.set_ylabel("Mean Squared Error (MSE Loss)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(title="Learning Rate")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    # 8 fictional daily study-hour values and paired quiz marks
    study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
    quiz_marks = np.array([42.0, 48.0, 55.0, 62.0, 68.0, 74.0, 81.0, 88.0], dtype=float)

    base_stats = summarize_vector(study_hours)
    paired_stats = analyze_paired_vectors(study_hours, quiz_marks)

    print("=== 1. Study Hours Summary (Normal 8-Day Sample) ===")
    for k, v in base_stats.items():
        print(f"  {k}: {v}")

    print("\n=== 2. Paired Relationship (Study Hours vs. Quiz Marks) ===")
    for k, v in paired_stats.items():
        print(f"  {k}: {v}")

    # Deliberate outlier test (5.0 -> 25.0 hours)
    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    outlier_stats = summarize_vector(outlier_hours)
    print("\n=== 3. Outlier Sensitivity Comparison (5.0 -> 25.0) ===")
    for k in base_stats:
        print(f"  {k}: normal={base_stats[k]} -> outlier={outlier_stats[k]}")

    # Gradient descent comparison across three learning rates
    rates = [0.01, 0.05, 0.1]
    loss_curves: dict[float, list[float]] = {}
    print("\n=== 4. Gradient Descent Loss Comparison (w0 = 0.0, 15 iterations) ===")
    for lr in rates:
        w_hist, l_hist = run_gradient_descent(study_hours, quiz_marks, learning_rate=lr, steps=15, initial_w=0.0)
        loss_curves[lr] = l_hist
        print(f"  rate={lr}: initial_loss={l_hist[0]}, final_loss={l_hist[-1]}, final_w={w_hist[-1]}")

    plot_loss_curves(loss_curves, "loss_vs_iteration.png")
    assert Path("loss_vs_iteration.png").exists()
    print("\nSaved plot: loss_vs_iteration.png")


if __name__ == "__main__":
    main()
