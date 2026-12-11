# Theory checks

`sage.theory` provides executable counterparts of the statements in the appendix.

* **Delayed ACI lemma** (`conformal_bound.py`). `simulate_delayed_aci` runs the recursion with the cap rules of the lemma
  (empty region for `alpha >= 1`, cap for `alpha <= 0`) on adversarial score sequences (stationary, level shift, alternating
  extremes, bursts). `check_lemma` verifies `-gamma(1-eps)(d+1) < alpha_t < 1 + gamma eps (d+1)` and
  `|mean e_t - eps| <= (1 + gamma (d+1)) / (gamma (T-d))`.
* **Mixture moments and directional radius** (`mixture.py`). Decomposition `n^T Sigma_bar n = sum_m pi_m n^T Sigma_m n + Var_m(n^T mu_m)`,
  the planar ratio `rho(n)/rho_iso = sqrt(cos^2 theta + (lambda_2/lambda_1) sin^2 theta)` and the Lipschitz bound of `rho`.
* **Conditional safety** (`safety.py`). `adversarial_closed_loop` simulates the HOCBF-QP against commands that steer at the obstacle
  and at teammates, with bounded disturbances and initial states satisfying the lemma's condition (iv), and reports violations of
  the obstacle and pair constraints together with the relaxation tiers that were needed.
* **Complexity** (`complexity.py`). Parameter counts and measured FLOPs of the encoder, forecaster, denoiser and critic, and the
  planning-event FLOPs implied by the sampler settings.

`python scripts/verify_theory.py` runs all checks and exits with a non-zero status if one fails.
