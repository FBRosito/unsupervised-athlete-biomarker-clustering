// Aplicacao do modelo a uma coorte nova SEM reestimar parametros populacionais.
// mu, Sigma_u e Sigma_e entram como DADOS, fixados no posterior da coorte propria.
// Apenas os interceptos individuais dos novos atletas sao inferidos.
data {
  int<lower=1> N;
  int<lower=1> T;
  array[N, T] vector[2] y;
  real<lower=2> nu;
  array[T] vector[2] mu_fixed;          // medias temporais da coorte propria
  cov_matrix[2] Sigma_u_fixed;          // covariancia dos interceptos
  cov_matrix[2] Sigma_e_fixed;          // escala residual
}
transformed data {
  matrix[2, 2] L_u = cholesky_decompose(Sigma_u_fixed);
  matrix[2, 2] L_e = cholesky_decompose(Sigma_e_fixed);
}
parameters {
  array[N] vector[2] u_raw;
}
transformed parameters {
  array[N] vector[2] u;
  for (i in 1:N) u[i] = L_u * u_raw[i];
}
model {
  for (i in 1:N) u_raw[i] ~ std_normal();
  for (i in 1:N)
    for (t in 1:T)
      y[i, t] ~ multi_student_t_cholesky(nu, mu_fixed[t] + u[i], L_e);
}
generated quantities {
  array[N, T] real deviation;
  for (i in 1:N)
    for (t in 1:T) {
      vector[2] z = mdivide_left_tri_low(L_e, y[i, t] - mu_fixed[t] - u[i]);
      deviation[i, t] = sqrt(dot_self(z));
    }
}
