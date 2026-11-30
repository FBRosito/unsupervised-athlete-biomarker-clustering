// Painel muscular CK + LDH: modelo hierarquico longitudinal bivariado Student-t.
// Especificacao identica a verificada nas fases 3/3B e ajustada na fase 4; muda
// apenas o motor de amostragem (NUTS/Stan no lugar do amostrador Gibbs/Metropolis
// proprio). Sigma_e e a matriz de ESCALA da Student-t, nao a covariancia:
// a covariancia implicada e Sigma_e * nu/(nu-2).
data {
  int<lower=1> N;                       // atletas
  int<lower=1> T;                       // tempos
  array[N, T] vector[2] y;              // log(marcador); indice 2 = [CK, LDH]
  real<lower=2> nu;                     // graus de liberdade, fixos
  real prior_mu_mean;                   // media da prior das medias temporais
  real<lower=0> prior_mu_sd;
  real<lower=0> prior_scale_sd;         // escala da half-Normal
  real<lower=0> lkj_eta;                // concentracao LKJ
}
parameters {
  array[T] vector[2] mu;                // medias por tempo e marcador
  vector<lower=0>[2] scale_u;           // escalas do intercepto aleatorio
  cholesky_factor_corr[2] L_u;
  vector<lower=0>[2] scale_e;           // escalas residuais
  cholesky_factor_corr[2] L_e;
  array[N] vector[2] u_raw;             // parametrizacao nao centrada
}
transformed parameters {
  array[N] vector[2] u;
  {
    matrix[2, 2] L_Su = diag_pre_multiply(scale_u, L_u);
    for (i in 1:N) u[i] = L_Su * u_raw[i];
  }
}
model {
  matrix[2, 2] L_Se = diag_pre_multiply(scale_e, L_e);

  for (t in 1:T) mu[t] ~ normal(prior_mu_mean, prior_mu_sd);
  scale_u ~ normal(0, prior_scale_sd);  // half-Normal pelo <lower=0>
  scale_e ~ normal(0, prior_scale_sd);
  L_u ~ lkj_corr_cholesky(lkj_eta);
  L_e ~ lkj_corr_cholesky(lkj_eta);
  for (i in 1:N) u_raw[i] ~ std_normal();

  for (i in 1:N)
    for (t in 1:T)
      y[i, t] ~ multi_student_t_cholesky(nu, mu[t] + u[i], L_Se);
}
generated quantities {
  real corr_random = multiply_lower_tri_self_transpose(L_u)[1, 2];
  real corr_resid  = multiply_lower_tri_self_transpose(L_e)[1, 2];
  // desvio individual: magnitude de Mahalanobis do residuo, por atleta e tempo
  array[N, T] real deviation;
  {
    matrix[2, 2] L_Se = diag_pre_multiply(scale_e, L_e);
    for (i in 1:N)
      for (t in 1:T) {
        vector[2] z = mdivide_left_tri_low(L_Se, y[i, t] - mu[t] - u[i]);
        deviation[i, t] = sqrt(dot_self(z));
      }
  }
}
