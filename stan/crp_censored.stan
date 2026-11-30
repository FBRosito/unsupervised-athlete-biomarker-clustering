// CRP longitudinal univariada com censura a esquerda no limite de quantificacao.
// Observacoes no piso do ensaio nao sao tratadas como concentracoes medidas:
// contribuem com a funcao de distribuicao acumulada ate o limite, isto e,
// "algum valor abaixo do LOQ", que e o que o ensaio de fato informa.
data {
  int<lower=1> N;                       // atletas
  int<lower=1> T;                       // tempos
  array[N, T] real y;                   // log(CRP); valor no piso = log(LOQ)
  array[N, T] int<lower=0, upper=1> censored;   // 1 = abaixo do LOQ
  real log_loq;                         // log do limite de quantificacao
  real<lower=2> nu;
  real prior_mu_mean;
  real<lower=0> prior_mu_sd;
  real<lower=0> prior_scale_sd;
}
parameters {
  vector[T] mu;
  real<lower=0> scale_u;
  real<lower=0> scale_e;
  vector[N] u_raw;
}
transformed parameters {
  vector[N] u = scale_u * u_raw;
}
model {
  mu ~ normal(prior_mu_mean, prior_mu_sd);
  scale_u ~ normal(0, prior_scale_sd);
  scale_e ~ normal(0, prior_scale_sd);
  u_raw ~ std_normal();
  for (i in 1:N)
    for (t in 1:T) {
      real m = mu[t] + u[i];
      if (censored[i, t] == 1)
        target += student_t_lcdf(log_loq | nu, m, scale_e);   // P(y < LOQ)
      else
        target += student_t_lpdf(y[i, t] | nu, m, scale_e);
    }
}
generated quantities {
  // fracao da variancia atribuivel a diferencas estaveis entre atletas,
  // com o residuo na escala de DP implicado da Student-t
  real implied_resid_sd = scale_e * sqrt(nu / (nu - 2));
  real between_share_pct =
      100 * square(scale_u) / (square(scale_u) + square(implied_resid_sd));
}
