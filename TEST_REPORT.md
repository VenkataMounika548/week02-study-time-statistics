# Test Report — Week 02 Study-Time Statistics & Gradient Descent

| Case ID | Scenario / Input | Expected Behavior | Actual Behavior | Result |
| :--- | :--- | :--- | :--- | :--- |
| **TC-01** | Normal 8-day `study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]` | `mean = 2.8125`, `median = 2.75`, `pop_var (ddof=0) = 1.5586`, `sample_var (ddof=1) = 1.7812` | Exact match on mean, median, population variance/SD, and sample variance/SD | **PASS** |
| **TC-02** | Paired `study_hours` and `quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]` | `dot_product = 1606.0`, positive covariance, Pearson `r ≈ 0.994997` | `dot_product = 1606.0`, `pop_cov = 18.6406`, `sample_cov = 21.3036`, `r = 0.994997` | **PASS** |
| **TC-03** | Controlled variation: replace `5.0 -> 25.0` (deliberate outlier) | Mean and variance increase sharply while median remains `2.75` | `mean` jumped `2.8125 -> 5.3125`, `pop_var` jumped `1.5586 -> 56.2461`, `median` stayed `2.75` | **PASS** |
| **TC-04** | Gradient descent on `L(w) = mean((w*x - y)^2)` from `w0 = 0.0` at rates `0.01`, `0.05`, `0.1` | Loss decreases across 15 iterations for all three rates; `0.05` converges fastest without overshooting | `0.01` dropped `4417.75 -> 173.50`; `0.05` dropped `4417.75 -> 161.59` in 2 steps; `0.1` overshot slightly on step 1 (`w1 = 40.15`, `loss = 3561.36`) before settling to `344.85` | **PASS** |
| **TC-05** | Boundary: constant vector `[5, 5, 5, 5, 5, 5, 5, 5]` (`std = 0`) | Raises clear `ValueError` instead of returning `NaN` or division-by-zero warning | Raised `ValueError: Pearson correlation is undefined when at least one vector is constant (zero standard deviation).` | **PASS** |
