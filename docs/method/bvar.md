# The Bayesian vector autoregression behind the second paper

Technical specification of the vector autoregression that *Risks and Uncertainty in Monetary
Policy* ([P2]) uses to prepare three of its inputs, and of its implementation in this package.
It stands next to [`methodology.md`](methodology.md), which specifies the synthesis itself and
takes those inputs as given ([§12.7](methodology.md#127-auxiliary-constructions-outside-the-package)).
Sections of this document are cited in the code as "bvar §n".

Statements marked *(own derivation)*, *(own note)* or *(own check)* are not in the sources.

**Status: the estimation (§3–§7) and the predictive simulation (§8) are implemented and tested
on simulated data (`src/bvar/`, `test/test_bvar.jl`). The objects of [P2] for December 2018
(§9) have been computed locally from the authors' data: spreads and correlations agree with the
authors' saved results, and the centre of three of the five forecasts differs from theirs by
0.02 to 0.04, more than sampling accounts for and not explained (§12.1). Conditional forecasts
and the conversion of the 2007 references (§10) are specified and not implemented.**

## Contents

1. [What the model is for](#1-what-the-model-is-for)
2. [Sources, and what is taken from each](#2-sources-and-what-is-taken-from-each)
3. [The model](#3-the-model)
4. [The prior](#4-the-prior)
5. [Posterior and marginal likelihood](#5-posterior-and-marginal-likelihood)
6. [Hyperparameters](#6-hyperparameters)
7. [Computation](#7-computation)
8. [Predictive simulation](#8-predictive-simulation)
9. [The objects of the second paper](#9-the-objects-of-the-second-paper)
10. [Conditional forecasts and the references of December 2007](#10-conditional-forecasts-and-the-references-of-december-2007)
11. [The reference implementation: settings, data, quirks](#11-the-reference-implementation-settings-data-quirks)
12. [Replication targets and how close the package is](#12-replication-targets-and-how-close-the-package-is)
13. [Interface](#13-interface)
14. [Tests](#14-tests)
15. [Milestones](#15-milestones)
16. [References](#16-references)

---

## 1. What the model is for

[P2] takes three things from a large Bayesian vector autoregression of the United States
economy, the model of Crump et al. (2025) estimated with the prior selection of Giannone, Lenza
and Primiceri (2015), **[GLP]**:

| Use in [P2] | What the model supplies | Where it enters the package |
|---|---|---|
| Gaussian copula of the joint analysis (appendix A.3) | correlation of GDP growth and core PCE inflation, four quarters ahead, across predictive draws | `RisksAndUncertainty.dec2018.correlation` |
| Outlook-at-Risk reference for core PCE inflation (appendix B) | quantiles of CPI and of core PCE inflation, four quarters ahead | `RisksAndUncertainty.dec2018.var_quantiles`, then `core_pce_percentiles` (methodology (12.5)) |
| References of December 2007 (appendix D) | conversion of a density for annual-average growth into quantiles of growth over four quarters, by conditional forecasts | `RisksAndUncertainty.dec2007.blackbook`, `.spf` |

Until this document the three were inputs read from the authors' files. With the model in the
package the first two are computed from data (§9); the third needs conditional forecasts (§10).

The model needs data the package cannot ship: the authors' file holds series from a commercial
data provider (§11.2). The package therefore ships the estimator and no data set. Everything is
tested on simulated data, and the comparison with the authors' numbers is a local computation
(§12), as for the Typst replication.

## 2. Sources, and what is taken from each

- **[GLP]** Giannone, Lenza and Primiceri (2015): the model, the priors, the closed-form marginal
  likelihood, the hyperpriors, the sampler. The formulas of §3–§7 are theirs unless marked.
- **[P2]**, appendices A.3, B and D: what is done with the draws (§9, §10).
- **[M2]**, folder `LargeBVAR/`: the settings of the run behind [P2] (§11.1), the data (§11.2)
  and the saved results that are the targets (§12). The estimation routines in that folder are
  the public code of [GLP], redistributed in [M2] under CC BY-ND 4.0. **No code is adapted from
  it.** It has been read for the facts a replication needs — which options were on, the bounds
  and the constants — and those are listed in §11.1. The implementation is written from the
  formulas below, and deliberately computes several things differently (§7, §11.3).

Notation: $n$ variables, $p$ lags, $T$ observations after the first $p$ are set aside as initial
conditions, $k=1+np$ coefficients an equation.

## 3. The model

$$
y_t = c + A_1 y_{t-1} + \dots + A_p y_{t-p} + \varepsilon_t,\qquad \varepsilon_t\sim N(0,\Sigma). \tag{3.1}
$$

With $x_t=(1,\,y_{t-1}',\dots,y_{t-p}')'$, $B=(c,A_1,\dots,A_p)'$ of size $k\times n$, and the
observations stacked in rows, $Y$ ($T\times n$) and $X$ ($T\times k$):

$$
Y = XB + E,\qquad \operatorname{vec}(E)\sim N(0,\ \Sigma\otimes I_T). \tag{3.2}
$$

Variables enter in levels or log levels (§11.2): the model is not differenced, and the prior
below is what keeps a model of this size from overfitting.

## 4. The prior

Conjugate normal–inverse-Wishart:

$$
\Sigma\sim IW(\Psi,\ d),\qquad \operatorname{vec}(B)\mid\Sigma\sim N\big(\operatorname{vec}(b),\ \Sigma\otimes\Omega\big), \tag{4.1}
$$

with $IW(\Psi,d)$ of density proportional to $|\Sigma|^{-(d+n+1)/2}\exp\{-\tfrac12\operatorname{tr}(\Psi\Sigma^{-1})\}$,
mean $\Psi/(d-n-1)$. Throughout $d=n+2$, the smallest integer for which the mean exists, and
$\Psi=\operatorname{diag}(\psi_1,\dots,\psi_n)$.

**Minnesota prior.** Each variable is a random walk a priori and coefficients on distant lags
are shrunk harder:

$$
b:\quad E[(A_1)_{ii}]=1,\ \text{all other coefficients } 0;\qquad
\Omega=\operatorname{diag}(\omega),\quad
\omega_{c}=V_c,\quad
\omega_{(s,j)}=\frac{\lambda^2}{s^{\alpha}}\,\frac{d-n-1}{\psi_j}, \tag{4.2}
$$

for the coefficient on lag $s$ of variable $j$, in every equation. $\lambda$ is the overall
tightness, $\alpha$ the decay with the lag, $V_c$ a large variance for the constant. The prior
variance of the coefficient of variable $j$ at lag $s$ in equation $i$ is then
$\lambda^2 s^{-\alpha}\,\Sigma_{ii}/(\psi_j/(d-n-1))$. A variable known to be stationary can be
given a prior mean of 0 on its own first lag in place of 1.

**Sum-of-coefficients prior** (Doan, Litterman and Sims 1984; "no cointegration"). With $\bar y_0$
the average of the $p$ initial observations, $n$ artificial observations

$$
Y^{+}=\frac{1}{\mu}\operatorname{diag}(\bar y_0),\qquad X^{+}=\big[\,0,\ Y^{+},\dots,Y^{+}\,\big]. \tag{4.3}
$$

They say that if every lag of a variable is at $\bar y_{0,i}$, so is its forecast. As $\mu\to0$
the model is one in first differences with no cointegration; as $\mu\to\infty$ the prior
vanishes. For a variable with prior mean 0 on its own lag the row of $Y^{+}$ is zero and that of
$X^{+}$ is kept: the observation then agrees with that prior mean.

**Single-unit-root prior** (Sims 1993; "dummy initial observation"). One artificial observation

$$
y^{++}=\frac{1}{\delta}\,\bar y_0',\qquad x^{++}=\Big[\frac1\delta,\ y^{++},\dots,y^{++}\Big]. \tag{4.4}
$$

It says that if all variables are at $\bar y_0$ they stay there. As $\delta\to0$ the model has
either a unit root in all variables without drift or is stationary with the constant tied to
the initial conditions.

Both are added to the sample as observations. Write $T_d$ for their number ($n$, $1$, $n+1$ or
$0$) and $Y_d$, $X_d$ for them stacked, the observation (4.4) first. With the prior mean (4.2)
and a unit coefficient on every own lag, $Y_d=X_d\,b$: they leave the prior mean of $B$ where
it is and tighten the prior in the directions they describe.

The hyperparameters are $\gamma=(\lambda,\ \mu,\ \delta,\ \psi,\ \alpha)$, some of them fixed
(§6).

## 5. Posterior and marginal likelihood

Let $Y_*=[Y;\,Y_d]$, $X_*=[X;\,X_d]$, $T_*=T+T_d$. Given $\gamma$:

$$
\hat B=(X_*'X_*+\Omega^{-1})^{-1}(X_*'Y_*+\Omega^{-1}b),\qquad
S=\hat E'\hat E+(\hat B-b)'\Omega^{-1}(\hat B-b),\quad \hat E=Y_*-X_*\hat B, \tag{5.1}
$$

$$
\Sigma\mid Y\sim IW\big(\Psi+S,\ T_*+d\big),\qquad
\operatorname{vec}(B)\mid\Sigma,Y\sim N\big(\operatorname{vec}(\hat B),\ \Sigma\otimes(X_*'X_*+\Omega^{-1})^{-1}\big). \tag{5.2}
$$

The density of a sample $(Y,X)$ of $T$ observations with $\gamma$ given and $B$, $\Sigma$
integrated out under (4.1) is

$$
m(Y,X;T)=\pi^{-nT/2}\,\frac{\Gamma_n\!\big(\tfrac{T+d}{2}\big)}{\Gamma_n\!\big(\tfrac d2\big)}\;
|\Omega|^{-n/2}\,|\Psi|^{d/2}\,\big|X'X+\Omega^{-1}\big|^{-n/2}\,\big|\Psi+S\big|^{-(T+d)/2}, \tag{5.3}
$$

with $\Gamma_n$ the multivariate gamma function and $S$ as in (5.1) for that sample. The
marginal likelihood of the data, with the artificial observations as part of the prior, is the
ratio

$$
p(Y\mid\gamma)=\frac{m(Y_*,X_*;\,T_*)}{m(Y_d,X_d;\,T_d)}. \tag{5.4}
$$

The denominator is the constant that makes the prior with the artificial observations a
density; it depends on $\gamma$ and cannot be dropped. Without artificial observations it is 1.

*(Own derivation.)* When $Y_d=X_d b$, the residual matrix of the artificial sample is zero and
its $\hat B$ is $b$, so $|\Psi|^{d/2}|\Psi+S_d|^{-(T_d+d)/2}=|\Psi|^{-T_d/2}$ in the
denominator. This fails in one case: a variable with prior mean 0 on its own lag under the
single-unit-root prior, whose observation (4.4) says the variable stays at $\bar y_{0,i}$ while
the prior mean says it returns to 0. The implementation evaluates (5.3) on the artificial sample
in full and does not rely on the shortcut; a test covers that case.

*(Own check.)* (5.3)–(5.4) are verified in the tests through the identity
$\log p(Y\mid\gamma)=\log p(Y\mid B,\Sigma)+\log p(B,\Sigma\mid\gamma)-\log p(B,\Sigma\mid Y,\gamma)$
at arbitrary $(B,\Sigma)$, the three terms being a Gaussian likelihood and two
normal–inverse-Wishart densities with the parameters of (4.1) updated by the artificial
observations, and of (5.2).

## 6. Hyperparameters

[GLP] treat $\gamma$ as unknown, with a prior, and the marginal likelihood (5.4) as its
likelihood:

$$
p(\gamma\mid Y)\ \propto\ p(Y\mid\gamma)\,p(\gamma). \tag{6.1}
$$

| Hyperparameter | Role | Prior | Bounds | If not estimated |
|---|---|---|---|---|
| $\lambda$ | overall tightness (4.2) | Gamma, mode 0.2, s.d. 0.4 | $[10^{-4},\,5]$ | — (always estimated) |
| $\mu$ | sum of coefficients (4.3) | Gamma, mode 1, s.d. 1 | $[10^{-4},\,50]$ | prior off |
| $\delta$ | single unit root (4.4) | Gamma, mode 1, s.d. 1 | $[10^{-4},\,50]$ | prior off |
| $\psi_i$ | scale of $\Sigma$ (4.1) | $\psi_i/(d-n-1)\sim$ inverse gamma, shape and scale $0.02^2$ | $[\hat\sigma_i^2/100,\ 100\,\hat\sigma_i^2]$ | $\psi_i=(d-n-1)\,\hat\sigma_i^2$ |
| $\alpha$ | lag decay (4.2) | none (flat on its range) | $[0.1,\,5]$ | $\alpha=2$ |

$\hat\sigma_i^2$ is the residual variance of a first-order autoregression with a constant for
variable $i$, on the $T$ observations of the sample (so $T-1$ residuals and $T-3$ degrees of
freedom). The gamma density with mode $m$ and standard deviation $s$ has shape and scale

$$
\kappa=\frac{2+m^2/s^2+\sqrt{(4+m^2/s^2)\,m^2/s^2}}{2},\qquad \vartheta=\sqrt{s^2/\kappa}. \tag{6.2}
$$

The inverse gamma prior on $\psi_i$ is calibrated by [GLP] for data in logs times 4; with data
in logs times 100 and rates in percent (§11.2) it is far from the data, which is one reason to
fix $\psi$ at the autoregressive variances, as the run behind [P2] does.

The constant has $V_c=10^7$.

## 7. Computation

### 7.1 Evaluating (5.1)–(5.3)

*(Own note; the reference code works with eigenvalues of $\Omega^{1/2}X'X\Omega^{1/2}$.)* The
variables are levels of trending series next to a constant with a variance of $10^7$:
$X'X+\Omega^{-1}$ is badly conditioned, and forming it squares the condition number of $X$. The
prior is instead added to the sample as $k$ further rows,

$$
\tilde X=\begin{bmatrix}X_*\\ \Omega^{-1/2}\end{bmatrix},\qquad
\tilde Y=\begin{bmatrix}Y_*\\ \Omega^{-1/2}b\end{bmatrix}, \tag{7.1}
$$

and one orthogonal-triangular factorisation $\tilde X=QR$ gives everything:

$$
\hat B=R^{-1}Q'\tilde Y,\qquad S=(\tilde Y-\tilde X\hat B)'(\tilde Y-\tilde X\hat B),\qquad
\log\big|X_*'X_*+\Omega^{-1}\big|=2\sum_i\log|R_{ii}|. \tag{7.2}
$$

$(X_*'X_*+\Omega^{-1})^{-1}=R^{-1}R^{-\prime}$, so a draw from (5.2) is
$\hat B+R^{-1}Z\,L'$ with $Z$ a $k\times n$ matrix of standard normals and $LL'=\Sigma$; no
inverse is formed. $\log|\Psi+S|$ is computed as $\sum_i\log\psi_i+\log|I+\Psi^{-1/2}S\Psi^{-1/2}|$
by a Cholesky factorisation.

### 7.2 The mode of the hyperparameters

Each estimated hyperparameter is mapped from its interval $[\ell,u]$ to the real line by
$\theta=\log\frac{\gamma-\ell}{u-\gamma}$, and $\log p(Y\mid\gamma)+\log p(\gamma)$ is maximised
over $\theta$ by a quasi-Newton method (BFGS with a backtracking line search and gradients by
central differences), started at $\lambda=0.2$, $\mu=\delta=1$, $\alpha=2$,
$\psi_i=\hat\sigma_i^2$. The Jacobian of the map is *not* part of the objective: the mode is that
of $p(\gamma\mid Y)$ in $\gamma$.

### 7.3 The sampler

A random-walk Metropolis algorithm on $\gamma$ itself:

1. proposal $\gamma'\sim N(\gamma,\ c^2\,H^{-1})$, with $H$ the Hessian of
   $-\log p(\gamma\mid Y)$ at the mode and $c=2.38/\sqrt q$ for $q$ estimated
   hyperparameters, the step that is efficient on a normal target (Roberts, Gelman and Gilks
   1997); the keyword `scale` multiplies it;
2. a proposal outside the bounds of §6 is rejected;
3. otherwise it is accepted with probability $\min\{1,\ p(\gamma'\mid Y)/p(\gamma\mid Y)\}$;
4. given the current $\gamma$, whether new or repeated, one draw of $(B,\Sigma)$ from (5.2).

The chain starts at a draw from the proposal centred on the mode. The first draws are
discarded.

*(Own note.)* $H$ is computed by central differences at the mode, in $\gamma$, and made positive
definite through its eigenvalues if it is not. The reference code uses instead the approximation
to the inverse Hessian left by its optimiser, transformed back to $\gamma$, with a scale set
by hand (§11.3). On the model of [P2] ($q=2$, $c=1.68$) the package accepts 36% of its
proposals; on the simulated model of the tests 38% with two hyperparameters and 29% with six.

### 7.4 Cost

One evaluation is a factorisation of a $(T_*+k)\times k$ matrix. For the model of [P2]
($n=34$, $p=5$, $k=171$, $T=235$) the mode is found in a fraction of a second, and the 25,000
iterations of its run, each with a draw of the coefficients and a simulated path, take about
forty seconds. The draws of the coefficients of that run would fill a gigabyte ($171\times34$
numbers each), so `bvar_forecast` can simulate while it samples and keep only the paths.

## 8. Predictive simulation

For each retained draw $(B^{(m)},\Sigma^{(m)})$ the model is iterated forward from the last $p$
observations with shocks drawn from $N(0,\Sigma^{(m)})$:

$$
y^{(m)}_{T+h}=c^{(m)}+\sum_{s=1}^{p}A^{(m)}_s\,y^{(m)}_{T+h-s}+\varepsilon^{(m)}_{T+h},\qquad h=1,\dots,H. \tag{8.1}
$$

The paths $\{y^{(m)}_{T+1},\dots,y^{(m)}_{T+H}\}_m$ are draws from the joint predictive
distribution, with the uncertainty about hyperparameters, coefficients and shocks. The reference
code obtains them with a simulation smoother on a state space whose future observations are
missing; with nothing observed in the future that is (8.1).

## 9. The objects of the second paper

Data are in the units of §11.2: $100\log$ of levels, rates in percent. For a variable in logs
the change over four quarters $y_{T+4}-y_T$ is its growth in percent (log points).

**Draws at the horizon.** With the sample ending in 2018:Q4 and $H=4$, for each draw $m$ the
vector

$$
x^{(m)}=\Big(\Delta_4\,\text{GDP},\ \Delta_4\,\text{core PCE prices},\ \text{unemployment rate},\ \Delta_4\,\text{PCE prices},\ \Delta_4\,\text{CPI}\Big)^{(m)}_{T+4}. \tag{9.1}
$$

**Copula correlation** ([P2, A.3]). The sample Pearson correlation matrix of the first four
components of $x$ across draws; the package uses its element (GDP, core PCE prices).

**Quantiles for the conversion of CPI into core PCE inflation** ([P2, B]). Sample quantiles of
the columns of $x$ at $(0.05, 0.15, 0.50, 0.85, 0.95)$ and at $(0.10, 0.25, 0.50, 0.75, 0.90)$,
the probabilities of the two references. Those of CPI and of core PCE prices at the second set
are the `var_quantiles` of methodology (12.5).

Sample quantiles are those of MATLAB's `quantile`: the $i$-th order statistic of $M$ draws is
the quantile at $(i-0.5)/M$, with linear interpolation between (Hyndman and Fan's definition 5).

## 10. Conditional forecasts and the references of December 2007

Not implemented. [P2, D] converts a density for annual-average growth, read off the Blackbook
chart or the survey's histogram, into quantiles of growth over four quarters:

1. a skew-t is fitted to the probabilities of the reference (the package's `fit_skewt` on a
   distribution function rather than on quantiles);
2. from the unconditional paths of §8, the draws of annual-average growth at the horizon,
   $\tilde y=\tfrac14\sum_{k=0}^{3}y_{T+4-k}-\tfrac14\sum_{k=4}^{7}y_{T+4-k}$;
3. each draw is moved to the quantile of the fitted skew-t at its rank among the draws;
4. for each draw the model is simulated again *conditionally on* its moved value of $\tilde y$,
   a linear combination of future and past values of one variable: a draw from a Gaussian
   state space with one exact linear restriction, which the reference code takes with a
   simulation smoother (Durbin and Koopman 2002);
5. the quantiles of $y_{T+4}-y_T$ across draws, to which a skew-t is fitted: these are the
   parameters shipped in `RisksAndUncertainty.dec2007`.

What it needs beyond §3–§8: a simulation smoother for the companion form of (3.1) with a
restriction on a linear combination of the state. The histogram of the Blackbook is read by the
authors from a chart ([P2, C]); the table of probabilities they obtained is printed in the
paper, so step 1 can start from it.

## 11. The reference implementation: settings, data, quirks

### 11.1 Settings of the run behind [P2] *([M2], `AGLW_LargeBVAR.m`)*

| Setting | Value |
|---|---|
| Lags | 5 |
| Sum-of-coefficients prior | on, $\mu$ estimated |
| Single-unit-root prior | off |
| $\psi$ | fixed at the autoregressive variances |
| $\alpha$ | fixed at 2 |
| Hyperpriors | on ($\lambda$ and $\mu$, as in §6) |
| Prior mean on own first lag | 1 for every variable |
| Draws | 25,000, the first 5,000 discarded |
| Scale of the proposal, $c$ | 4 (for the reference code's own $H^{-1}$) |
| Horizon | 12 quarters simulated; the objects of §9 use quarter 4 |
| Sample | from the first row of the data file, 1959:Q1, to 2018:Q4: 240 quarters, $T=235$ |

The script defines a start of estimation in 1960 and does not use it.

### 11.2 Data *([M2], `LargeBVAR/LBV_Data20251229.xlsx`)*

Quarterly, from 1959:Q1 to 2025 as distributed, 58 series of which 34 enter the model. Series in
logs enter as $100\log$; the others as they are.

| # | Series | Transformation |
|---|---|---|
| 1 | Real GDP | 100 log |
| 2–4 | Real consumption: durables, nondurables, services | 100 log |
| 5–7 | Real residential investment; nonresidential: equipment, structures | 100 log |
| 8–9 | Real exports, imports | 100 log |
| 10–11 | Real government consumption and investment: federal, state and local | 100 log |
| 12 | GDP price index | 100 log |
| 13–16 | PCE price index: total, durables, nondurables, services | 100 log |
| 17 | PCE price index excluding food and energy | 100 log |
| 18–19 | CPI: all items, excluding food and energy | 100 log |
| 20–22 | Business sector: output per hour, compensation per hour, unit labour cost | 100 log |
| 23 | Nonfarm payroll employment | 100 log |
| 24 | Unemployment rate | level |
| 25–26 | Industrial production: total, manufacturing | 100 log |
| 27 | Capacity utilisation, manufacturing | level |
| 28 | Housing starts | 100 log |
| 29 | Personal saving rate | level |
| 30–31 | Federal funds rate; 10-year Treasury yield | level |
| 32 | S&P 500 | 100 log |
| 33 | Oil price (West Texas Intermediate) | 100 log |
| 34 | ISM manufacturing index | level |

The series are identified by the mnemonics of a commercial provider (Haver Analytics), from
whom the file was downloaded; most of them are also published by their source agencies. The
file is part of [M2] (CC BY-ND 4.0) and of a commercial database: **it is not copied into the
repository**, and neither is anything derived from it beyond the summary numbers of §12. The
vintage is that of the download (the file name says December 2025), not of December 2018: the
model is estimated on revised data ending in 2018:Q4.

### 11.3 Quirks of the reference code *(own notes)*

1. **The hyperpriors are added only when an artificial-observation prior is on.** With both the
   sum-of-coefficients and the single-unit-root priors off, the objective is the marginal
   likelihood alone, whatever the option says. The package adds them whenever they are asked
   for.
2. **The normalising constant uses the wrong exponent**, $T_*+d$ in place of $T_d+d$ on the
   residual term of the artificial sample. It has no effect when that residual term is zero
   (§5): always, except with the single-unit-root prior on and a variable declared stationary.
   The run behind [P2] has neither. The package uses $T_d+d$.
3. **Eigenvalues below $10^{-12}$ are set to zero** before taking logarithms of the two
   determinants. The package's factorisation (§7.1) has no such threshold.
4. **The proposal covariance is the optimiser's running approximation** to the inverse Hessian,
   started at ten times the identity and updated over the iterations the optimiser happened to
   take. It is not the curvature at the mode, and the scale $c=4$ of the run compensates for
   it. The package computes the Hessian (§7.3), so its $c$ is a different number.
5. **A rejected proposal costs a second evaluation**, to draw $(B,\Sigma)$ at the current
   $\gamma$. The package keeps the factorisation of the current state.
6. **The draws are not reproducible**: no seed is set.
7. **The bounds of $\alpha$ are checked on one side only** in the sampler (below, not above).
   Irrelevant when $\alpha$ is fixed.

## 12. Replication targets and how close the package is

The targets are in [M2], `LargeBVAR/results/201812_h4.mat`: 20,000 draws of (9.1) and what is
computed from them. They are themselves one run of a sampler, so agreement is to sampling
error.

**Correlation matrix** (GDP growth, core PCE inflation, unemployment rate, PCE inflation; four
quarters ahead):

| | GDP | Core PCE | Unemployment | PCE |
|---|---|---|---|---|
| GDP | 1 | 0.005 | −0.736 | 0.059 |
| Core PCE | | 1 | −0.129 | 0.880 |
| Unemployment | | | 1 | −0.167 |
| PCE | | | | 1 |

**Quantiles**:

| Probability | GDP | Core PCE | Unemployment | PCE | CPI |
|---|---|---|---|---|---|
| 0.05 | −1.119 | 0.712 | 3.171 | 0.026 | 0.078 |
| 0.15 | −0.213 | 1.137 | 3.535 | 0.676 | 0.892 |
| 0.50 | 1.300 | 1.844 | 4.154 | 1.792 | 2.238 |
| 0.85 | 2.842 | 2.547 | 4.774 | 2.861 | 3.582 |
| 0.95 | 3.751 | 2.955 | 5.131 | 3.492 | 4.369 |
| 0.10 | −0.567 | 0.966 | 3.390 | 0.425 | 0.550 |
| 0.25 | 0.312 | 1.386 | 3.749 | 1.076 | 1.363 |
| 0.75 | 2.293 | 2.299 | 4.563 | 2.488 | 3.122 |
| 0.90 | 3.217 | 2.708 | 4.918 | 3.109 | 3.893 |

### 12.1 The package on the authors' data *(own check, 3 December 2026)*

The model of §11.1 on the 34 series of §11.2 to 2018:Q4 ($T=235$), six runs of 20,000 draws
after 5,000 discarded, each about forty seconds. The mode is $\lambda=0.205$, $\mu=0.364$; 36% of
the proposals are accepted.

| | GDP | Core PCE | Unemployment | PCE | CPI |
|---|---|---|---|---|---|
| Mean, [M2] | 1.309 | 1.842 | 4.153 | 1.778 | 2.234 |
| Mean, package (six runs) | 1.265 | 1.838 | 4.171 | 1.759 | 2.204 |
| Standard error of one run's mean | 0.012 | 0.005 | 0.004 | 0.008 | 0.010 |
| Difference in standard errors | −3.7 | −0.7 | 4.3 | −2.3 | −2.9 |
| Standard deviation, [M2] | 1.478 | 0.682 | 0.598 | 1.048 | 1.295 |
| Standard deviation, package | 1.485 | 0.688 | 0.598 | 1.058 | 1.309 |
| Median, [M2] | 1.300 | 1.844 | 4.154 | 1.792 | 2.238 |
| Median, package | 1.265 | 1.840 | 4.171 | 1.764 | 2.209 |

The standard errors are from batch means of the authors' own draws, which behave almost as
independent ones (variance of the means of batches of 500: 1.1 to 1.4 times that of independent
draws).

**What agrees.** The spread of every forecast, to 0.015. The correlations: the largest
difference in the matrix is 0.014, on the one the package uses, growth with core PCE inflation
(−0.009 with a standard deviation of 0.005 over the runs, against 0.005); the others are within
0.011. Core PCE inflation throughout: every quantile within 0.012.

**What does not.** The whole distribution of GDP growth lies 0.03 to 0.06 lower than the
authors', that of CPI inflation 0.03 to 0.04 lower, that of the unemployment rate 0.01 to 0.02
higher: every one of the nine quantiles moves the same way. PCE inflation is lower too, by up
to 0.03. The largest difference in the table
of quantiles is 0.062 (GDP, probability 0.10). Three to four standard errors of the authors'
run: not sampling.

**What it is not.** The package's sampler, on these data: the posterior of
$(\lambda,\mu)$ integrated on a grid has means 0.205 and 0.385 (standard deviations 0.008 and
0.071), and the point forecast averaged over that grid is (1.271, 1.840, 4.169, 1.763, 2.209),
the means of the runs to 0.006. Nor a revision of the data after the results: the result file
was written in April 2026 and the data file in December 2025.

**What it may be.** The forecast of growth is sensitive to $\mu$: the point forecast is 1.42 at
$\mu=0.3$, 1.30 at the mode and 1.09 at $\mu=0.5$, and the posterior of $\mu$ is skewed to the
right, so its mean (0.385) gives less growth than its mode (0.364). The authors' means are close
to the point forecast *at the mode*, (1.299, 1.832, 4.159, 1.764, 2.215), and closest to the
model at $\lambda=0.18$, $\mu=0.33$: hyperparameters lower than the posterior mean would
produce their numbers, those of the posterior do not. That fits a chain of hyperparameters that
did not cover their posterior (its proposal is the optimiser's leftover approximation scaled by
hand, §11.3), but the chain is not saved and this is not established: the fit at one pair of
hyperparameters leaves core PCE inflation 0.016 off, three standard errors. The saved results
also hold two objects the shipped script does not compute, so they come from another version of
it.

**Consequence.** None for the tables of the package: the inputs of `RisksAndUncertainty` are the
authors' numbers (correlation 0.004987, the quantiles of CPI and core PCE inflation), and the
tables are computed from those. What the package's own run of the model would do to them
(a correlation of −0.009, quantiles of CPI inflation 0.03 lower) has not been computed.

## 13. Interface

```julia
fit = fit_bvar(Y; lags = 5,
               sum_of_coefficients = true, single_unit_root = true,   # the two priors of (4.3), (4.4)
               estimate_psi = true, estimate_alpha = false,           # which hyperparameters are estimated
               hyperpriors = true, stationary = Int[])                # variables with prior mean 0 on their own lag
fit.hyperparameters         # (lambda, mu, delta, psi, alpha) at the mode
fit.coefficients, fit.covariance                                      # (5.1) at the mode: B̂ and the mode of Σ

fit.mode, fit.names, fit.curvature                                    # the free hyperparameters; minus the Hessian there
fit.converged

draws = bvar_draws(fit, 20_000; burnin = 5_000, scale = 1, rng)      # §7.3; scale multiplies the step 2.38/√q
draws.coefficients          # k × n × M
draws.covariances           # n × n × M
draws.hyperparameters       # the chain; draws.acceptance its acceptance rate

paths = bvar_forecast(draws, 4; rng)                                  # §8: H × n × M
paths, acceptance = bvar_forecast(fit, 4; draws = 20_000, burnin = 5_000, scale = 1, rng)   # the same, keeping no coefficients
```

`Y` is a matrix with one row a period and one column a variable, already transformed. The
defaults of `fit_bvar` are those of [GLP]; the run of [P2] is
`fit_bvar(Y; lags = 5, single_unit_root = false, estimate_psi = false)`.

Rows of the coefficient matrix: the constant first, then the $n$ coefficients of lag 1, of lag
2, and so on; one column an equation.

## 14. Tests

On simulated data only (`test/test_bvar.jl`, tag `bvar`):

- (5.3)–(5.4) against the identity of §5 at arbitrary $(B,\Sigma)$, with each combination of
  the two artificial-observation priors;
- (7.2) against the textbook formulas (5.1) on a well-conditioned problem;
- the gamma parameters (6.2): mode and standard deviation recovered;
- the same identity with a variable declared stationary under the single-unit-root prior, where
  the shortcut of §5 fails, and with $V_c=10^7$;
- (7.2) against the textbook formulas (5.1) on a well-conditioned problem; shrinkage — $\hat B$
  goes to $b$ as $\lambda$ falls and to least squares as the prior loosens;
- the hyperpriors (6.2), the bounds and what is fixed when a hyperparameter is not estimated;
- the mode: zero gradient in the free hyperparameters, inside the bounds, and no higher point
  on a grid;
- draws of (5.2) with the hyperparameters held still: mean of $B$ and of $\Sigma$, covariance of
  the coefficients of an equation, against their closed forms;
- the sampler: the chain stays inside the bounds, acceptance in a sensible range, and for a
  model with two hyperparameters, integrated on a grid, their posterior means and the standard
  deviation of $\lambda$;
- (8.1): with shocks off the paths are the iterated point forecast; the one-step predictive
  covariance is $\Sigma$; simulating from stored draws and while sampling agree;
- what is refused: too few observations, a constant variable, missing values.

The comparison with [M2] (§12.1) is a local computation on data that are not in the repository
(`replication/bvar/compare.jl`, in the local folder that is never committed).

## 15. Milestones

These continue the list of [`implementation.md`](implementation.md).

| # | Milestone | Done when |
|---|---|---|
| M15 | The model, its priors and marginal likelihood; the mode of the hyperparameters | tests of §14 on (5.3)–(5.4), (7.2), (6.2) and the mode pass — **done** |
| M16 | The sampler, draws of coefficients, predictive simulation | tests of §14 on the draws, the sampler and (8.1) pass — **done** |
| M17 | The objects of [P2] for December 2018 from the authors' data | correlation and quantiles of §12 within sampling error — **run; spreads and correlations agree, the centre of three forecasts does not (§12.1)** |
| M18 | Conditional forecasts with a linear restriction; the conversion of the 2007 references | the skew-t parameters of the two references of December 2007 within sampling error |

## 16. References

- Crump, R. K., Eusepi, S., Giannone, D., Qian, E. and Sbordone, A. M. (2025). A large Bayesian
  VAR of the United States economy. Federal Reserve Bank of New York Staff Report 976 (as cited
  by [P2]).
- Doan, T., Litterman, R. and Sims, C. (1984). Forecasting and conditional projection using
  realistic prior distributions. *Econometric Reviews* 3(1), 1–100.
- Durbin, J. and Koopman, S. J. (2002). A simple and efficient simulation smoother for state
  space time series analysis. *Biometrika* 89(3), 603–616.
- Giannone, D., Lenza, M. and Primiceri, G. E. (2015). Prior selection for vector
  autoregressions. *Review of Economics and Statistics* 97(2), 436–451. — **[GLP]**
- Roberts, G. O., Gelman, A. and Gilks, W. R. (1997). Weak convergence and optimal scaling of
  random walk Metropolis algorithms. *Annals of Applied Probability* 7(1), 110–120.
- Sims, C. A. (1993). A nine-variable probabilistic macroeconomic forecasting model. In *Business
  Cycles, Indicators, and Forecasting*, NBER.
- **[P2]**, **[M2]**: see the references of [`methodology.md`](methodology.md#15-references).
