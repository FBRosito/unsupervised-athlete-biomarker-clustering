// Variante de sensibilidade: mesma especificacao do painel muscular, mas com
// priors inversa-Wishart sobre as matrizes de covariancia (a parametrizacao da
// fase 3), em vez de half-Normal nas escalas + LKJ nas correlacoes.
// Sigma_e continua sendo a matriz de ESCALA da Student-t.
data {
  int<lower=1> N;
  int<lower=1> T;
  array[N, T] vector[2] y;
  real<lower=2> nu;
  real prior_mu_mean;
  real<lower=0> prior_mu_sd;
  real<lower=2> iw_df;                  // graus de liberdade da inversa-Wishart
  real<lower=0> iw_scale_diag;          // diagonal da matriz de escala
}
transformed data {
  matrix[2, 2] S0 = diag_matrix(rep_vector(iw_scale_diag, 2));
}
parameters {
  array[T] vector[2] mu;
  cov_matrix[2] Sigma_u;
  cov_matrix[2] Sigma_e;
  array[N] vector[2] u;
}
model {
  for (t in 1:T) mu[t] ~ normal(prior_mu_mean, prior_mu_sd);
  Sigma_u ~ inv_wishart(iw_df, S0);
  Sigma_e ~ inv_wishart(iw_df, S0);
  u ~ multi_normal(rep_vector(0, 2), Sigma_u);
  for (i in 1:N)
    for (t in 1:T)
      y[i, t] ~ multi_student_t(nu, mu[t] + u[i], Sigma_e);
}
generated quantities {
  real scale_random_1 = sqrt(Sigma_u[1, 1]);
  real scale_random_2 = sqrt(Sigma_u[2, 2]);
  real corr_random = Sigma_u[1, 2] / sqrt(Sigma_u[1, 1] * Sigma_u[2, 2]);
  real scale_resid_1 = sqrt(Sigma_e[1, 1]);
  real scale_resid_2 = sqrt(Sigma_e[2, 2]);
  real corr_resid = Sigma_e[1, 2] / sqrt(Sigma_e[1, 1] * Sigma_e[2, 2]);
  array[N, T] real deviation;
  {
    matrix[2, 2] L_Se = cholesky_decompose(Sigma_e);
    for (i in 1:N)
      for (t in 1:T) {
        vector[2] z = mdivide_left_tri_low(L_Se, y[i, t] - mu[t] - u[i]);
        deviation[i, t] = sqrt(dot_self(z));
      }
  }
}
