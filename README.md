# Week 02 Deliverable: Mathematics & Statistics for Machine Learning (Study-Time Statistics)

## Purpose & Limitations
This project implements descriptive statistics, vector inner products, covariance/correlation analysis, outlier sensitivity testing, and batch gradient descent optimization on a synthetic 8-day student study-time and quiz-score dataset.

### Key Observations & Limitations
* **Outlier Sensitivity (`5.0 -> 25.0` hours):** Replacing a single observation (`5.0 -> 25.0`) shifts the arithmetic mean from `2.8125` to `5.3125` (+88.9%) and inflates population variance from `1.5586` to `56.2461` (more than 36x), whereas the median remains completely unchanged at `2.75`. Additionally, `25.0` study hours in a single 24-hour day violates physical domain limits and highlights why outlier checks must precede modeling.
* **Learning Rate Overshooting Observation (`0.01` vs. `0.05` vs. `0.1`):** Because the gradient at `w = 0` is `-401.5`, a step size of `0.1` jumps directly to `w_1 = 40.15` (overshooting the optimum `w* ≈ 21.20`), causing slower damped convergence (`loss = 344.85` at step 14) compared to `rate = 0.05` (`loss = 161.59`), while `rate = 0.01` decreases steadily (`loss = 173.50`).
* **Correlation Does Not Imply Causation:** Although `study_hours` and `quiz_marks` exhibit a strong positive linear correlation (`r = 0.994997`), this tiny 8-point teaching sample cannot prove that extra study hours alone caused higher marks—confounding factors such as prior subject familiarity, sleep, or quiz difficulty are not modeled.
* **Single-Parameter Model Limitation:** Fitting a zero-intercept line `y_hat = w * x` leaves a minimum MSE floor of `161.58` because the synthetic marks include a positive baseline offset (~`30` marks at `0` hours). Adding a bias parameter `b` (`y_hat = w * x + b`) would reduce residual error further.

---

## Variance & Covariance Conventions
Both conventions are explicitly computed and labeled in `study_time_statistics.py`:
* **Population convention (`ddof=0`):** Divides squared deviations by $n = 8$ (`pop_variance_ddof0 = 1.5586`, `pop_std_ddof0 = 1.2484`).
* **Sample convention (`ddof=1`):** Divides squared deviations by $n - 1 = 7$ (`sample_variance_ddof1 = 1.7812`, `sample_std_ddof1 = 1.3346`).

---

## Data Provenance & Manual Verification
* **Data Provenance:** Self-created synthetic teaching dataset of 8 paired observations (`study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]` and `quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`) defined inside `study_time_statistics.py`.
* **Hand-Calculation Cross-Checks:**
  * **Mean:** $(1.0 + 1.5 + 2.0 + 2.5 + 3.0 + 3.5 + 4.0 + 5.0) / 8 = 22.5 / 8 = 2.8125$
  * **Median:** Average of 4th and 5th sorted values $= (2.5 + 3.0) / 2 = 2.75$
  * **Dot Product:** $1(42) + 1.5(48) + 2(55) + 2.5(62) + 3(68) + 3.5(74) + 4(81) + 5(88) = 1606.0$
  * **First Gradient Step ($w_0 = 0.0, \alpha = 0.1$):**
    * Initial MSE loss $L(0) = \frac{1}{8}\sum y_i^2 = 35342 / 8 = 4417.75$
    * Gradient $\frac{dL}{dw}(0) = \frac{2}{8}\sum x_i(-y_i) = -2(1606.0)/8 = -401.5$
    * Updated weight $w_1 = 0.0 - 0.1(-401.5) = 40.15$

---

## Environment Setup
1. Open a terminal inside the `week02-study-time-statistics` directory.
2. Create and activate a virtual environment:
   * **Windows:**
     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```
   * **macOS / Linux:**
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     ```
3. Install required packages:
   ```bash
   python -m pip install numpy matplotlib
   ```

---

## Execution Order
1. **Reproduce Sheet 3 walkthrough examples:**
   ```bash
   python walkthrough_reproduction.py
   ```
2. **Run independent study-time statistics, outlier comparison, and gradient descent plot:**
   ```bash
   python study_time_statistics.py
   ```
3. **Run unit and boundary tests:**
   ```bash
   python test_study_statistics.py
   ```

---

## Expected Output & Generated Files
Running `study_time_statistics.py` prints the descriptive statistics, dot product/covariance/correlation, outlier comparison, and gradient descent loss progression across learning rates `0.01`, `0.05`, and `0.1`, and saves:
* `loss_vs_iteration.png`: Line plot comparing MSE loss trajectories across all three learning rates over 15 iterations.
