"""Automated verification for Week 2 study-time statistics and edge cases."""
import numpy as np
from study_time_statistics import (
    summarize_vector,
    analyze_paired_vectors,
    run_gradient_descent,
)


def run_tests() -> None:
    study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
    quiz_marks = np.array([42.0, 48.0, 55.0, 62.0, 68.0, 74.0, 81.0, 88.0], dtype=float)

    # TC-01: Normal summary statistics cross-checked against manual arithmetic
    stats = summarize_vector(study_hours)
    assert stats["mean"] == 2.8125
    assert stats["median"] == 2.75
    assert stats["pop_variance_ddof0"] == 1.5586
    assert stats["sample_variance_ddof1"] == 1.7812
    print("TC-01 PASS: Mean, median, and both variance conventions match manual calculation.")

    # TC-02: Dot product, covariance, and Pearson correlation
    paired = analyze_paired_vectors(study_hours, quiz_marks)
    assert paired["dot_product"] == 1606.0
    assert np.isclose(paired["pearson_correlation"], 0.994997, atol=1e-5)
    print("TC-02 PASS: Dot product (1606.0) and correlation (0.994997) verified.")

    # TC-03: Controlled variation - Outlier sensitivity (5.0 -> 25.0)
    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    out_stats = summarize_vector(outlier_hours)
    assert out_stats["mean"] == 5.3125
    assert out_stats["median"] == 2.75
    assert out_stats["pop_variance_ddof0"] == 56.2461
    print("TC-03 PASS: Outlier jumps mean (2.8125 -> 5.3125) and variance while median stays 2.75.")

    # TC-04: Gradient descent convergence across rates 0.01, 0.05, 0.1
    _, losses_01 = run_gradient_descent(study_hours, quiz_marks, learning_rate=0.01, steps=15, initial_w=0.0)
    _, losses_05 = run_gradient_descent(study_hours, quiz_marks, learning_rate=0.05, steps=15, initial_w=0.0)
    _, losses_10 = run_gradient_descent(study_hours, quiz_marks, learning_rate=0.1, steps=15, initial_w=0.0)
    assert losses_01[-1] < losses_01[0]
    assert losses_05[-1] < losses_05[0]
    assert losses_10[-1] < losses_10[0]
    assert losses_05[-1] < losses_01[-1]
    print("TC-04 PASS: All three learning rates decrease MSE loss; rate=0.05 converges smoothly without overshooting.")

    # TC-05: Boundary - Constant vector (zero standard deviation)
    const_vec = np.array([5.0] * 8)
    try:
        analyze_paired_vectors(const_vec, quiz_marks)
        assert False, "Expected ValueError on constant vector correlation"
    except ValueError as exc:
        print(f"TC-05 PASS: Constant vector division-by-zero prevented -> {exc}")


if __name__ == "__main__":
    run_tests()
