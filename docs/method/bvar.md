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
0.02 to 0.04, more than sampling accounts for (§12.1). Conditional forecasts
(§10) are implemented and tested on simulated data too; with them the references of December
2007 have been converted locally from the paper's histograms: the shape of both agrees with the
authors', and both lie lower than theirs, by 0.12 and by 0.06 (§12.2). The authors' own code,
run on the same data, gives the package's numbers in both cases and not the saved ones: the
differences are between their saved results and their shipped code, and where the saved
results come from is not established (§12.3).**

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
package the first two are computed from data (§9) and the third from data and the histograms
printed in the paper (§10). They remain inputs all the same: the data are not in the package,
and the package's own numbers are close to the authors' but not theirs (§12).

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

*(Own note.)* The search has three rules because it failed without them on simulated data
(`test/test_bvar.jl`, "the search for the mode where it used to fail"):

1. The first approximation to the inverse Hessian is the identity divided by the largest
   component of the gradient. Before the first update it is replaced by $(s'y/y'y)\,I$
   (Nocedal and Wright 2006, (6.20)), and no coordinate of $\theta$ moves by more than 1 in
   one iteration. Without the scaling the first step is minus the gradient, which for a large
   model runs to thousands. That step took the logit of $\lambda$ to a region where the
   posterior is flat but higher than at the start. The gradient there is zero, so the search
   reported convergence on the lower bound of $\lambda$. With the priors of [P2], twelve
   random walks with drift and four lags ended four units of log posterior below the mode.
   Two samples of 34 of them, with five lags, ended 43 and 65 units below. Each coordinate
   is clipped on its own. Scaling the whole direction down to its longest coordinate stalled
   the search when a mode is on a bound: the logit running to infinity took the whole step,
   and the other coordinates moved by a thousandth. Random walks in units of $10^{-5}$, where
   $\psi$ ends on its upper bound, then did not converge in a thousand iterations.
2. A step is taken only if it lowers the objective. Near the minimum the Armijo term is
   smaller than the rounding error of the objective, so a step that changed nothing kept being
   accepted until the iterations ran out.
3. The posterior can have more than one mode. Twelve series around a common trend have one
   mode with $\mu$ small and another, 58.5 units higher (four lags), with $\mu$ near its upper
   bound. From
   the starting values above, the search found the first. So the search also starts from the
   three highest points of a grid in which:
   - $\lambda\in\{0.001,0.01,0.05,0.2,1\}$;
   - $\mu,\delta\in\{0.03,0.3,3,30\}$ when they are estimated;
   - the other hyperparameters are at their starting values;
   - each chosen point is at least two grid steps from the others in some coordinate.

   The highest end point is kept. That of the usual start is kept unless another is higher by
   more than $10^{-6}$, or is as high (within $10^{-6}$) and converged where the usual start
   did not.

On the authors' data (§12) these rules leave the mode where it was, to $10^{-6}$ in each
hyperparameter.

*(Own note.)* A hyperparameter whose posterior rises up to a bound of its range (§6) has its
mode on the bound: there the range, not the data, sets it. It happens on simulated data with
`estimate_alpha = true`, where $\alpha$ runs to its upper bound, 5, and with flat hyperpriors on
white noise, where $\mu$ runs to 50. The search cannot reach the bound, where $\theta$ is
infinite. It stops where the gradient in $\theta$, about the distance to the bound times the
slope in $\gamma$, is below its tolerance: from $10^{-5}$ to $10^{-10}$ of the range inside,
reporting convergence. Central differences at that point had steps of half the distance to the
bound, and gave rounding noise for the curvature. On five samples with $\alpha$ on its bound
they gave $-42{,}660$, $-1{,}573$, 180, 228 and 546, where the one-sided value is 0.49, 0.17,
5.9, 0.25 and 0.14. Hence three more rules, after the search:

4. A hyperparameter within $10^{-3}$ of its range of a bound is moved onto the bound if the
   posterior there is at least as high as where the search stopped, and no lower than
   $10^{-6}$ of the range inside: it still rises up to the bound. The second condition is
   needed. The search can stop more than twice as far from the bound as a peak inside, and the
   bound is then higher than where it stopped although the posterior falls toward it. On
   quadratics with a peak from $2\cdot10^{-5}$ to $5\cdot10^{-4}$ of the range inside, the
   first condition alone moved 14 searches of 42 onto the bound. A peak inside stays where the
   search left it.
5. One on a bound, or within $10^{-6}$ of its range of one, is reported: `fit_bvar` warns and
   names it. `converged` stays true, as the search did converge, to a mode on the bound.
6. Its row and column of the curvature are by one-sided differences: the central differences
   are taken one step inside the bound, so that they reach the bound and no further. The step
   is $10^{-3}|\gamma_i|$, as inside, but no less than $10^{-6}\min(1,\,u_i-\ell_i)$ and no
   more than a quarter of the range; not half the distance to the bound. The posterior also
   falls from the bound with a slope $g_i$, a one-sided difference of second order at the same
   step, and the diagonal entry is $\max(h_{ii},\,g_i^2)$, with $h_{ii}$ the second
   difference. Near the bound the posterior is about an exponential of mean $1/g_i$ where the
   slope dominates, and half a normal of scale $1/\sqrt{h_{ii}}$ where the second difference
   does: the proposal of §7.3 follows the narrower.

For $\alpha$ and $\mu$ on their bounds in the cases of §7.3 the second difference dominates, and
the slope changes nothing. For $\psi$ on its bound with random walks in units of $10^{-5}$ (rule
1) the slope does: $1/g_i$ is 1.6 to 2.4 hundred-thousandths of the range, $1/\sqrt{h_{ii}}$
2.8 to 3.5 thousandths. The floor of the step is relative to the range where the range is
shorter than 1. A floor of $10^{-6}$ alone, as before, is larger than the whole range of $\psi$
there (6.4 to $9.6\cdot10^{-9}$): the step was then a quarter of the range, and the differences
spanned half of it. Where the range is longer than 1, as it is for $\lambda$, $\mu$, $\delta$
and $\alpha$, the steps are those of before.

On the authors' data (§12) both modes are inside their ranges, and rules 4–6 change nothing.

### 7.3 The sampler

A random-walk Metropolis algorithm on $\gamma$ itself:

1. proposal $\gamma'\sim N(\gamma,\ c^2\,H^{-1})$, with $H$ the Hessian of
   $-\log p(\gamma\mid Y)$ at the mode and $c=2.38/\sqrt q$ for $q$ estimated
   hyperparameters, the step that is efficient on a normal target (Roberts, Gelman and Gilks
   1997); the keyword `scale` multiplies it;
2. a proposal outside the bounds of §6 is rejected;
3. otherwise it is accepted with probability $\min\{1,\ p(\gamma'\mid Y)/p(\gamma\mid Y)\}$;
4. given the current $\gamma$, whether new or repeated, one draw of $(B,\Sigma)$ from (5.2).

The chain starts at a draw from the proposal centred on the mode, reflected at any bound it
crosses. The first draws are discarded.

*(Own note.)* The reference code draws again until a draw falls inside the bounds (§11.3). A
hyperparameter whose mode is on a bound is inside only if the draw moves it inward, which it
does with probability one half. With $k$ of them, and a proposal uncorrelated among them, as in
the case below, a draw is inside with probability $2^{-k}$. The package drew at most a thousand
times, and with sixteen $\psi$ on their bounds (random walks in units of $10^{-5}$, §7.2) it
found no start. A smaller `scale` did not help: it shortens the step but keeps its direction.
Reflected, the draw is inside at once. The chain then mixes badly *(own check, 8 December 2026,
on the random walks of the tests and on others drawn with another generator)*. At `scale` 1 it
accepts at most 1.3% of its proposals, and one chain in four stayed at its start for 5,000
iterations; at 0.3 it accepts 13–29%. In 25,000 draws after 5,000, two chains at each of the
two scales, the effective sample size of every hyperparameter is 4 to 41. Fixing $\psi$, or data
in other units, is the remedy that `bvar_draws` gives.

*(Own note.)* $H$ is computed by central differences at the mode, in $\gamma$ (one-sided for a
hyperparameter on a bound, and no less than the square of the slope there, §7.2), and made
positive definite through its eigenvalues if it is not. The reference code uses instead the
approximation to the inverse Hessian left by its optimiser, transformed back to $\gamma$, with a
scale set by hand (§11.3). On the model of [P2] ($q=2$, $c=1.68$) the package accepts 36% of its
proposals; on the simulated model of the tests 38% with two hyperparameters and 29% with six.

*(Own note.)* The eigenvalues are those of $D^{-1/2}HD^{-1/2}$, with $D$ the diagonal of $H$
(raised, where it is smaller, to $16/(u_i-\ell_i)^2$, the curvature at which the limit below
binds), and none is taken below $10^{-10}$ of the largest. So neither their rounding nor that
floor depends on the units of the hyperparameters. Taken from $H$ itself, they did. With $\psi$
on its bound in units of $10^{-5}$ (§7.2), the diagonal of $H$ runs from 1.6 to $10^{22}$, and
to $10^{26}$ with the slope. The rounding error of the decomposition was then larger than the
eigenvalues of $\lambda$, $\delta$ and $\mu$, and their proposal had steps of less than a
ten-thousandth of their posterior's width. With the slope of §7.2 as well, that chain (six
hyperparameters) accepts about 15% of its proposals, where it accepted 4 in 10,000. In 40,000
draws after 10,000, four chains, the effective sample size is 360 to 880 for each $\psi$, 420
to 570 for $\mu$, 115 to 260 for $\delta$ and 30 to 260 for $\lambda$. The posteriors of
$\delta$ and $\lambda$ have long right tails ($\lambda$: mode 0.026, mean 0.07 to 0.08), which
a proposal shaped at the mode explores slowly. Where $H$ is well conditioned the change is
rounding: on the models of the tests the proposal and the draws moved by less than
$10^{-12}$, relative, and the acceptance rates did not change. In the cases of the table below
the proposal and the draws moved by rounding only, less than $10^{-13}$ relative, and the
acceptance rates did not change.

*(Own note.)* No standard deviation of the proposal, before the factor $c$, is taken larger than
a quarter of the range of its hyperparameter: where $H^{-1}$ gives more, its row and column are
scaled down to that. A posterior flat on the whole range has a standard deviation of 0.29 of
it. The rule matters where the posterior is nearly flat, as it can be next to a bound (§7.2):
for $\mu$ on its bound of 50 on white noise the curvature is $10^{-5}$, whose inverse gave a
standard deviation of 300 on a range of 50, and 2% of proposals were accepted. It also binds
for $\alpha$ at most interior modes when `estimate_alpha = true`: $\alpha$ has a flat prior, and
its posterior is wide. On the process of the tests (below), with seeds 501 to 508 and either
two lags and every hyperparameter estimated or five lags and the settings of [P2], $H^{-1}$ gave
$\alpha$ a standard deviation of 1.31 to 1.91, above the limit of 1.225, at 10 of the 12
interior modes. Those chains change, and mix about as well. On five of them *(own check, 5
December 2026: four chains each, 20,000 draws after 5,000)* the acceptance rate rose by 0.01 to
0.04; the effective sample size of $\alpha$ stayed about the same or rose in four and fell in
one, from 1,027–1,319 to 614–905; that of $\lambda$ rose in two. The limit does not bind at the
interior modes of the other tests or of the run of [P2].

*(Own note.)* The proposal is kept in the units $D^{1/2}$ above: the inverse of the scaled $H$,
limited as just said, and a step $c\,Lz$ divided element by element by the diagonal of
$D^{1/2}$, with $L$ its Cholesky factor. In the units of the hyperparameters the variance of
$\psi$ is of the order of $\psi^2$, which overflows for data in units of $10^{80}$ ($\psi$ near
$10^{160}$), and the sampler stopped. The finite differences of §7.2 are divided by one step at
a time, for the same reason. A curvature beyond the largest floating-point number is taken as
that number. For random walks in units of $10^{-45}$ that comes from the slope of the prior of
$\psi$ at its bound, and the posterior is narrower than the spacing of the numbers at $\psi$,
which then stays on its bound in the chain; in units of $10^{-78}$ with flat hyperpriors, from
the second difference itself, and the proposal is wider in $\psi$ than the posterior. Data in
such units are far from those the prior of $\psi$ assumes, and fixing $\psi$ remains the remedy.

A proposal beyond a bound is rejected (rule 2), so the chain stays valid with a mode on a bound;
how well it mixes is another matter. *(Own check, 5 December 2026: 20,000 draws after 5,000,
two chains for each case; lag-1 autocorrelation and effective sample size of the hyperparameter
on its bound; the posterior mean of that hyperparameter integrated on a grid.)*

| Case | Hyperparameter on its bound | Acceptance | Autocorrelation | Effective sample size | Mean of the chains (grid) |
|---|---|---|---|---|---|
| process of the tests, seed 1, 4 lags | $\alpha=5$ | 0.37 → 0.20 | 0.999 → 0.86 | 14–23 → 1,268–1,395 | 3.57, 3.79 → 3.81, 3.82 (3.83) |
| the same, 2 lags | $\alpha=5$ | 0.32–0.37 → 0.21–0.22 | 0.999–1.000 → 0.87–0.88 | 3–7 → 1,232–1,255 | 3.85, 2.50 → 3.75, 3.72 (3.70) |
| the same, seed 10, 4 lags | $\alpha=5$ | 0.41–0.44 → 0.16 | 1.000 → 0.86–0.87 | 3 → 1,199–1,232 | 4.08, 4.57 → 4.29, 4.33 (4.30) |
| the same, seed 7, 4 lags | $\alpha=5$ | 0.37 → 0.18 | 0.997 → 0.85–0.86 | 34–41 → 1,150–1,422 | 3.87, 4.03 → 4.04, 4.05 (4.05) |
| the same, seed 301, 2,000 periods, 4 lags | $\alpha=5$ | 0.41 → 0.13–0.14 | 0.984–0.988 → 0.87 | 82–146 → 973–1,027 | 4.50, 4.57 → 4.53, 4.57 |
| white noise, seed 21, 80 periods, 2 lags | $\mu=50$ | 0.02 → 0.37–0.38 | 0.98 → 0.77 | 197–228 → 2,622–2,641 | 26.1, 26.4 → 26.8, 27.6 (27.1) |

The process of the tests is that of `test/test_bvar.jl`, drawn with `Xoshiro(seed)`, 120
periods unless said otherwise; its models estimate $\lambda$, $\mu$ and $\alpha$, with
`single_unit_root = false` and `estimate_psi = false`. The white noise has three variables and
flat hyperpriors, $\lambda$ and $\mu$ estimated.

The other hyperparameters did not all gain. With four chains of 20,000 draws after 5,000 for
each case of $\alpha$, the effective sample size of $\mu$ fell by 1.5 to 3 times in every case:
from 423–1,227 to 202–565 in the samples of 120 periods, and from 153–476 to 82–197 in the long
one. That of $\lambda$ fell in one case, seed 10, from 1,450–1,981 to 562–771; it rose in three
of the other four. The chains before held $\alpha$ still, so $\lambda$ and $\mu$ mixed only
within their distribution given $\alpha$; a chain over the whole posterior mixes more slowly. A smaller `scale` does not bring $\mu$ back: at 0.5, for seed 10, 38% of proposals
are accepted, and the effective sample size of $\alpha$ rises to 1,864–1,999 but that of $\mu$
is 234–297. With a hyperparameter on its bound many proposals fall beyond it and are rejected;
acceptance rates of 0.13 to 0.22, as in the rows of $\alpha$ in the table, are what that gives
at `scale = 1`.

### 7.4 Cost

One evaluation is a factorisation of a $(T_*+k)\times k$ matrix. For the model of [P2]
($n=34$, $p=5$, $k=171$, $T=235$) the mode is found from its four starts in under a second, and the 25,000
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

### 10.1 A forecast given a linear combination of the path

Fix a draw $(B,\Sigma)$. The path $y_{T+1},\dots,y_{T+H}$ of (8.1) is linear in its shocks, so
jointly normal, and so is any linear combination of it with what is already observed,

$$
r=\sum_{h=1}^{H}w_h'\,y_{T+h}+\sum_{k\ge0}v_k'\,y_{T-k}, \tag{10.1}
$$

the second sum being a known number. A forecast *conditional on* $r=\rho$ is a draw from the
normal distribution of the path given that. *(Own derivation.)* It is obtained from an
unconditional path $y^u$, with its combination $r^u$, by a move along one direction:

$$
y_{T+h}=y^u_{T+h}+g_h\,(\rho-r^u),\qquad
g_h=\frac{\operatorname{Cov}(y_{T+h},\,r)}{\operatorname{Var}(r)}. \tag{10.2}
$$

This is the regression of the path on the combination: what is left of $y^u$ after it is
independent of $r^u$, so (10.2) has the conditional distribution whatever $\rho$ is, also when
$\rho$ is chosen as a function of $r^u$. The two moments come from two recursions over the
horizon. Backwards, what a shock of period $h$ does to the combination:

$$
\ell_h=w_h+\sum_{s=1}^{\min(p,\,H-h)}A_s'\,\ell_{h+s},\qquad
\operatorname{Var}(r)=\sum_{h=1}^{H}\ell_h'\,\Sigma\,\ell_h;
$$

forwards, the response of the path to the shocks $\Sigma\,\ell_h$:

$$
c_h=\Sigma\,\ell_h+\sum_{s=1}^{\min(p,\,h-1)}A_s\,c_{h-s},\qquad g_h=c_h/\operatorname{Var}(r).
$$

$\sum_h w_h'g_h=1$, so the restriction holds exactly. The reference code takes the same draw
with a simulation smoother (Durbin and Koopman 2002) on the companion form with the combination
as a further observable, a measurement variance of $10^{-12}$ and a variance of $10^{-7}$ on the
initial state; (10.2) is what that computes, without the two approximations.

The coefficients are those of the posterior given the sample: the condition moves the shocks,
not $(B,\Sigma)$. Waggoner and Zha (1999) show how to let it inform the coefficients too;
neither [P2] nor the package does.

**Three kinds of target** for the combination, `condition = weights => target` in
`bvar_forecast`:

- a number $\rho$, the same for every draw: a conditional forecast in the usual sense;
- one number a draw;
- a distribution $G$: the combination is given the distribution $G$ across the draws, each draw
  keeping its rank,

$$
\rho^{(m)}=G^{-1}\!\left(\frac{\operatorname{rank}\big(r^{u,(m)}\big)-\tfrac12}{M}\right). \tag{10.3}
$$

This is the monotone map that carries the model's distribution of $r$ onto $G$ ([P2, D], "optimal
transport"): the variable moves to its new distribution, and every other variable follows
through (10.2), draw by draw.

One restriction only. Several at once (a path for a variable) are the same computation with a
matrix in place of $\operatorname{Var}(r)$ and are not implemented.

### 10.2 From annual averages to growth over four quarters

The Blackbook and the Survey of Professional Forecasters of December 2007 give probabilities
for growth of 2008 on 2007 in annual averages; the synthesis is about growth over the four
quarters of 2008. [P2, D] converts one into the other with the model estimated to 2007:Q4, in
five steps.

**Step 1, a skew-t for the annual average.** The histogram ([P2, C];
`dec2007.annual_average`) gives the probability of growth below each edge of its bins; a skew-t
is fitted to those as quantiles (`fit_skewt` on `histogram_percentiles`). The Blackbook's last
edge has probability one and drops out.

| Growth below | −2 | −1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|---|---|
| Blackbook | 0.045 | 0.080 | 0.165 | 0.345 | 0.585 | 0.790 | 0.940 | 0.995 | 1 |
| Survey | 0.0022 | 0.0066 | 0.0279 | 0.1007 | 0.3507 | 0.8009 | 0.9727 | 0.9937 | 0.9984 |

*(Own check.)* The fits are skew-t $(3.47,\ 2.45,\ -2.69,\ 15.7)$ for the Blackbook and
$(2.52,\ 0.85,\ -0.44,\ 5.3)$ for the survey, with root mean squared errors of 0.10 and 0.06
points of growth. [M2] does not hold the authors' fits of this step.

**Step 2, the combination.** Annual-average growth at the horizon, in the units of §9:

$$
\tilde y=\frac14\sum_{k=0}^{3}y_{T+4-k}-\frac14\sum_{k=4}^{7}y_{T+4-k}, \tag{10.4}
$$

a combination (10.1) of GDP with weights $\tfrac14$ on the four quarters of the forecast and
$-\tfrac14$ on the last four of the sample.

**Step 3, the move.** (10.3) with $G$ the skew-t of step 1.

**Step 4, the conditional forecast.** (10.2), and from it growth over the four quarters,
$y_{T+4}-y_T$, for each draw.

**Step 5, a skew-t for the result.** Quantiles of those draws, and a skew-t fitted to them: the
reference of the synthesis.

Steps 2 to 4 are one call:

```julia
weights = zeros(8, n); weights[1:4, gdp] .= -1/4; weights[5:8, gdp] .= 1/4
paths, _ = bvar_forecast(fit, 4; condition = weights => annual)       # annual: the skew-t of step 1
growth = paths[4, gdp, :] .- Y[end, gdp]
```

**What the sources do not say** *(own note)*. The script of [M2] that does this is not in the
package; only its functions and its result (`BB200712_h4.mat`) are. Not known: at which
probabilities the quantiles of step 5 are taken, and the settings of the two fits. The
reference function for the move ([M2], `ML_TransportCDF.m`) uses the rank over $M$ without the
half, and a distribution function tabulated from −20 to 20 in steps of 0.001, so that its
highest draw is sent to 20.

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

1. **The sampler adds the hyperpriors only when an artificial-observation prior is on.** The
   optimiser's objective (`logMLVAR_formin`), which gives the mode and its log posterior, adds
   them whenever they are asked for; the sampler's target (`logMLVAR_formcmc`) nests them in a
   test on the sum-of-coefficients and single-unit-root priors. With both off, the reference
   finds the mode of one density and samples another, which differs by the log hyperprior of
   $\lambda$ (0.284 at $\lambda=0.3$). The package adds them in both, whenever they are asked
   for, and agrees with the reference's mode (to $3\times10^{-10}$ in the log posterior there).
2. **The normalising constant of the artificial sample is wrong in two ways.** Its residual term
   is evaluated at the prior mean $b$ (`betahatd=b`) and not at the regression of the artificial
   sample, and it carries the exponent $T_*+d$ in place of $T_d+d$. Neither matters when that
   residual term is zero (§5): always, except with the single-unit-root prior on and a variable
   declared stationary. There the first is the decisive error: the residual at $b$ is
   $\bar y_i/\delta$, while the true one is close to zero, because the constant (prior variance
   $10^7$) absorbs it. With the true residual the wrong exponent moves the value by about
   $5\times10^{-5}$; with the residual at $b$ even the right exponent leaves an error of 2–97 log
   points, and together they make the objective rise without bound as $\delta\to0$: on a test
   sample the reference puts $\delta$ on its bound $10^{-4}$ with a log posterior of $+1672$,
   where the package has $\delta=0.734$ and $-592$. The run behind [P2] has neither prior on.
   The package evaluates the term in full (§5).
3. **Eigenvalues below $10^{-12}$ are set to zero** before taking logarithms of the two
   determinants. The package's factorisation (§7.1) has no such threshold.
4. **The proposal covariance is the optimiser's running approximation** to the inverse Hessian,
   started at ten times the identity and updated over the iterations the optimiser happened to
   take. It is not the curvature at the mode, and the scale $c=4$ of the run compensates for
   it. The package computes the Hessian (§7.3), so its $c$ is a different number. That
   approximation is not even the same from one run to the next: where the optimiser meets a
   cliff it perturbs its search direction with random numbers, and what it leaves behind then
   depends on the state of the generator. On the sample to 2007:Q4 three seeds gave acceptance
   rates of 48, 33 and 1.4 percent (§12.3).
5. **A rejected proposal costs a second evaluation**, to draw $(B,\Sigma)$ at the current
   $\gamma$. The package keeps the factorisation of the current state.
6. **The draws are not reproducible**: no seed is set.
7. **The bounds of $\alpha$ are checked on one side only** in the sampler (below, not above).
   Irrelevant when $\alpha$ is fixed.
8. **The coefficients at the mode come from the normal equations**, $X'X$ plus the prior
   precision, which on the data of §11.2 is badly conditioned: a reciprocal condition number of
   about $10^{-11}$ at the mode ($1.5\times10^{-11}$ for the sample to 2018, $2.2\times10^{-11}$
   to 2007), and MATLAB warns that it is close to singular at a few far trial points of the line
   search (5 of 74 evaluations for 2018, 5 of 170 for 2007). The mode it finds is the package's
   all the same (§12.3); the package does not form that matrix (§7.1).
9. **The conditional forecast with several draws drifts** (`VARcf_DKcks`). The initial state is
   overwritten inside the loop over draws, so each draw after the first starts where the
   previous one ended, while the smoother assumes the true initial state: the restricted
   combination still meets its target, and the other variables drift (with a unit root and a
   constant, linearly: one call with 4000 draws moves a variable four quarters ahead from 606
   in the first draw to 1692 in the last, where 4000 calls with one draw each average 606.3,
   which the package matches). Every caller in [M2] passes one draw, as do the local drivers
   of §12.3, so no result is affected.
10. **The start of the chain is drawn again until it falls inside the bounds**, with no limit
    on the number of draws (`bvarGLP.m`). With $k$ hyperparameters on their bounds that takes
    about $2^k$ draws (§7.3). In the run behind [P2] no hyperparameter is on a bound.

## 12. Replication targets and how close the package is

The targets are in [M2], `LargeBVAR/results/201812_h4.mat`: 20,000 draws of (9.1) and what is
computed from them. They are themselves one run of a sampler, so agreement is to sampling
error. They are the targets because the tables of [P2] were computed from them; they are not
what the script shipped with them gives on the data shipped with them (§12.3).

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
after 5,000 discarded, each about forty seconds, seeds 1 to 6 (a local run of 3 December 2026,
with the package at 0.3.0; another run with the same seeds gives the same
numbers to the seventh digit). The mode is $\lambda=0.205$, $\mu=0.364$; 36% of the proposals
are accepted.

| | GDP | Core PCE | Unemployment | PCE | CPI |
|---|---|---|---|---|---|
| Mean, [M2] | 1.309 | 1.842 | 4.153 | 1.778 | 2.234 |
| Mean, package (six runs) | 1.265 | 1.839 | 4.171 | 1.759 | 2.204 |
| Standard error of one run's mean | 0.012 | 0.005 | 0.004 | 0.008 | 0.010 |
| Difference in standard errors | −3.6 | −0.7 | 3.9 | −2.3 | −2.9 |
| Standard deviation, [M2] | 1.478 | 0.682 | 0.598 | 1.048 | 1.295 |
| Standard deviation, package | 1.484 | 0.688 | 0.597 | 1.059 | 1.309 |
| Median, [M2] | 1.300 | 1.844 | 4.154 | 1.792 | 2.238 |
| Median, package | 1.265 | 1.842 | 4.173 | 1.764 | 2.210 |

The standard errors are from batch means of the authors' own draws, which behave almost as
independent ones (variance of the means of batches of 500: 1.1 to 1.4 times that of independent
draws); the differences are the package's mean less the authors', over that standard error, the
authors' means taken unrounded.

**What agrees.** The spread of every forecast, to 0.015. The correlations: the largest
difference in the matrix is 0.014, on the one the package uses, growth with core PCE inflation
(−0.009 with a standard deviation of 0.005 over the runs, against 0.005); the others are within
0.011. Core PCE inflation throughout: every quantile within 0.015.

**What does not.** The whole distribution of GDP growth lies 0.03 to 0.06 lower than the
authors', that of CPI inflation 0.03 to 0.04 lower, that of the unemployment rate 0.01 to 0.02
higher: every one of the nine quantiles moves the same way. PCE inflation is lower too, by up
to 0.03. The largest difference in the table
of quantiles is 0.058 (GDP, probability 0.10). Three to four standard errors of the authors'
run: not sampling.

**What it is not.** The package's sampler, on these data: the posterior of
$(\lambda,\mu)$ integrated on a grid has means 0.205 and 0.385 (standard deviations 0.008 and
0.071), and the point forecast averaged over that grid is (1.271, 1.840, 4.169, 1.763, 2.209),
the means of the runs to 0.006. Nor a revision of the data after the results: the result file
was written in April 2026 and the data file in December 2025.

Nor the authors' code: their script, run on these data, gives the package's
numbers and not the saved ones (§12.3). The difference is between their saved results and
their shipped code.

**What it may be.** The forecast of growth is sensitive to $\mu$: the point forecast is 1.42 at
$\mu=0.3$, 1.30 at the mode and 1.09 at $\mu=0.5$, and the posterior of $\mu$ is skewed to the
right, so its mean (0.385) gives less growth than its mode (0.364). The authors' means are close
to the point forecast *at the mode*, (1.299, 1.832, 4.159, 1.764, 2.215), and closest to the
model at $\lambda=0.18$, $\mu=0.33$: hyperparameters lower than the posterior mean would
produce their numbers, those of the posterior do not. That fits a chain of hyperparameters that
did not cover their posterior. The reference sampler can produce such a chain (§12.3), but on
these data, run here, it does not: its chain has the means of the posterior. And the fit at
one pair of hyperparameters leaves core PCE inflation 0.016 off, three standard errors. The
saved results also hold two objects the shipped script does not compute, so they come from
another version of it; what else differed in that version, or in its data, is not known
(§12.3).

**Consequence.** None for the tables of the package: the inputs of `RisksAndUncertainty` are the
authors' numbers (correlation 0.004987, the quantiles of CPI and core PCE inflation), and the
tables are computed from those. With the package's own run of the model in their place (a
correlation of −0.009; quantiles of CPI inflation 0.03 lower, which move the converted
percentiles of core PCE inflation by 0.009 at most and the fitted reference from
$(1.308,\ 0.747,\ 1.007)$ to $(1.303,\ 0.756,\ 1.009)$), the joint panel of [P2] keeps its
reading and loses its digits: effective sample sizes up to 1.3 points higher, misclassification
rates within 0.001, weights within 0.003. Of its 20 printed numbers 6 are then reproduced to
the digit, 6 within one unit and 8 further away, against 13, 4 and 3 with the authors' inputs
(methodology §13.5). The effective sample sizes of that panel are that sensitive to the scale
of the inflation reference.

### 12.2 The references of December 2007 *(own check, 3 December 2026)*

Targets ([M2], `BB200712_h4.mat`, the row for GDP): the skew-t of the two references for growth
over the four quarters of 2008, Blackbook $(4.215,\ 3.592,\ -2.312,\ 14.43)$ and survey
$(3.010,\ 1.526,\ -0.574,\ 8.80)$. These are fits; the draws they were fitted to are not saved.

The package: the model of §11.1 on the same series to 2007:Q4 ($T=191$; mode $\lambda=0.233$,
$\mu=0.303$), the conversion of §10.2 with the histograms of [P2, C], three runs of 20,000
draws. Quantiles of growth over the four quarters:

| Probability | 0.05 | 0.15 | 0.25 | 0.50 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|
| Blackbook, [M2] | −3.47 | −1.24 | −0.09 | 1.78 | 3.31 | 4.04 | 5.20 |
| Blackbook, package | −3.58 | −1.38 | −0.21 | 1.65 | 3.20 | 3.93 | 5.08 |
| Survey, [M2] | −0.32 | 0.80 | 1.38 | 2.40 | 3.36 | 3.89 | 4.85 |
| Survey, package | −0.38 | 0.76 | 1.34 | 2.33 | 3.30 | 3.83 | 4.81 |

Across the runs the standard deviation of a quantile is 0.03 at most: the ranks fix most of
what is random.

**What agrees.** The shape of both references. A skew-t fitted to the package's quantiles at
$(0.10, 0.25, 0.50, 0.75, 0.90)$ is $(4.09,\ 3.60,\ -2.27,\ 14.5)$ for the Blackbook: scale,
skewness and degrees of freedom of the authors' fit, with the location 0.12 lower. For the
survey it is $(2.77,\ 1.44,\ -0.40,\ 7.4)$, which as parameters looks further from theirs than
it is: the quantiles are within 0.07. The probability of a fall in output is 27.3 percent for
the Blackbook (25.9 in [M2]) and 7.2 for the survey (7.0).

**What does not.** Both distributions lie lower than the authors': the Blackbook by 0.11 to
0.14 at every quantile, the survey by 0.04 to 0.07: a shift, the same along each distribution.
Not sampling, and not the reading of the chart: with the first reading of [P2, C] in place of
the third the quantiles come closer, but the fitted skew-t has another shape altogether ($\nu$
of 10; of 5 with the second reading).

**What it is not.** The way the package conditions and moves the draws: the authors' functions
for the same five steps, called on the same data, give the package's quantiles (§12.3).

**What it may be.** Not established. The step-5 probabilities and the settings of the fits are
unknown (§10.2) but move the location by 0.05 at most. The result file holds the same objects
for PCE prices, so the authors may have imposed the two annual averages together, which changes
what the model says about growth given both; the histograms for prices are not in the paper.
And the saved results of December 2018 are not those of the shipped code either (§12.3):
whatever differed there, in the script or in the data, may have differed here.

**Consequence.** The inputs of `RisksAndUncertainty.dec2007` stay the authors' parameters. With
the package's own in their place the first table of [P2] would read, for the Blackbook: weights
0.246, 0.009, 0.246, 0.215, 0.246, 0.011, 0.026 in place of 0.238, 0.009, 0.238, 0.238, 0.238,
0.011, 0.027; every EMR within 0.008; effective sample sizes up to 1.6 points higher; residual
divergence 0.067 in place of 0.070. For the survey: weights within 0.002, every EMR within
0.006, effective sample sizes up to 2.1 points higher, residual divergence 0.044 in place of
0.048. The reading of the table changes in one place: against the Blackbook four components
share the largest weight with the authors' reference, and with the package's "Stronger domestic
demand" leaves that tie. The digits do not survive: of the 46 numbers the two panels print, 4
are reproduced to the digit, 2 within one unit and 40 further away, against 42, 4 and none with
the authors' references. The tables of [P2] need the authors' parameters.

### 12.3 The authors' code on the authors' data *(own check, 4 December 2026)*

The differences of §12.1 and §12.2 are between the package and the results the authors
*saved*. [M2] ships the code as well, so the same data can be put through it: MATLAB R2026b,
in a copy of the package with nothing in it changed, as a black box.

**December 2018.** The script `AGLW_LargeBVAR.m` as shipped, four runs of 20,000 draws after
5,000 discarded, each from another seed, about six minutes a run. Its optimiser stops at
$\lambda=0.2049$, $\mu=0.3643$, against the package's 0.2049 and 0.3640. Of its proposals 19%
are accepted, in every run. Its chain has means 0.205 and 0.384 and standard deviations 0.008
and 0.069: those of the posterior on a grid (§12.1).

| | GDP | Core PCE | Unemployment | PCE | CPI |
|---|---|---|---|---|---|
| Mean, saved results | 1.309 | 1.842 | 4.153 | 1.778 | 2.234 |
| Mean, shipped script (four runs) | 1.264 | 1.835 | 4.171 | 1.755 | 2.200 |
| Mean, package (§12.1) | 1.265 | 1.839 | 4.171 | 1.759 | 2.204 |
| Standard deviation of the mean over the four runs | 0.012 | 0.006 | 0.005 | 0.004 | 0.004 |
| Saved less script, in standard errors | 3.8 | 1.3 | −3.8 | 2.7 | 3.3 |
| Package less script, in standard errors | 0.2 | 1.0 | −0.2 | 0.8 | 0.7 |
| Standard deviation, saved results | 1.478 | 0.682 | 0.598 | 1.048 | 1.295 |
| Standard deviation, shipped script | 1.483 | 0.686 | 0.596 | 1.059 | 1.308 |

The standard errors are those of the difference between two means, the draws taken as
independent, each with its own standard deviation (20,000 saved draws, 80,000 of the script,
120,000 of the package), the means unrounded. Over the nine quantiles of the five variables
the script is within 0.016 of the package and up to 0.066 from the saved results.

The correlation of growth with core PCE inflation, the one the package uses, needs more runs
than the table has. Over the four runs of the table it is −0.001 on average, from −0.004 to
0.005; over nine, those four and five more of the same script (seeds 1 and 5 to 8), it is
−0.006, from −0.018 to 0.005. One run of 20,000 draws estimates it with a standard deviation of
about 0.007, close to the spread between the nine (0.008). Against the nine the package's
−0.009, the mean of its six runs, is 0.9 standard errors away, and the saved 0.005, taken as
one run, is 1.45. The four runs of the table happen to lie at the top of that range: against
them alone the package would look two standard errors off, and the nine do not bear that out.

So the package reproduces what the authors' code does with the authors' data, and the saved
results are not a run of the shipped script on the shipped data.

**December 2007.** The script that converted the two references is not in [M2] (§10.2); its
functions are. A driver written for this check calls them unchanged along the five steps of
§10.2: their estimation, their fit of a skew-t to the histogram, their move of the draws to the
target (rank over $M$, on a grid), their conditional forecast (a simulation smoother, with the
annual average as an observation), on the histograms of [P2, C]. Three runs of 20,000 draws.
The mode is $\lambda=0.2327$, $\mu=0.3033$, the package's to four digits, and so are the two
skew-t fitted to the histograms. The conditioned average is on its target to $5\times10^{-8}$.

| Probability | 0.05 | 0.15 | 0.25 | 0.50 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|
| Blackbook, saved reference | −3.47 | −1.24 | −0.09 | 1.78 | 3.31 | 4.04 | 5.20 |
| Blackbook, authors' functions | −3.61 | −1.38 | −0.21 | 1.68 | 3.21 | 3.93 | 5.09 |
| Blackbook, package | −3.58 | −1.38 | −0.21 | 1.65 | 3.20 | 3.93 | 5.08 |
| Survey, saved reference | −0.32 | 0.80 | 1.38 | 2.40 | 3.36 | 3.89 | 4.85 |
| Survey, authors' functions | −0.41 | 0.77 | 1.35 | 2.34 | 3.30 | 3.84 | 4.82 |
| Survey, package | −0.38 | 0.76 | 1.34 | 2.33 | 3.30 | 3.83 | 4.81 |

The two routes — the gain of (10.2) with the rank less a half, a simulation smoother with the
rank on a grid — agree to 0.03, and both lie below the saved references by what §12.2 found.
This compares the package with the authors' functions as driven here, not with their script:
what that script did beyond the five steps stays unknown.

**The reference sampler depends on the seed.** In the three runs to 2007:Q4 it accepted 48, 33
and 1.4 percent of its proposals. The mode is the same in the three; the proposal is not, for
the reason of §11.3 (4): on this sample the optimiser meets a cliff and perturbs its search
with random numbers, and the approximation it leaves is the proposal's covariance. In the third
run the chain takes 286 distinct values in 20,000 draws; $\mu$ has mean 0.304 and standard
deviation 0.027, against 0.33 to 0.34 and 0.07 to 0.08 in the other two and in the package
(0.333 and 0.073); and the mean of unconditional growth over the four quarters is 1.39 against
1.35. The conversion is not affected (its quantiles are within 0.04 of the other two runs: the
restriction fixes the annual average). Nothing in the forecasts shows such a run: the variance
of the means of batches of 1,000 draws is 1.8 times that of independent draws there and 1.2 to
1.5 in the other two. On the sample to 2018:Q4 it did not happen in four seeds. The package's
proposal is the curvature at the mode (§7.3) and accepts 36 to 37 percent on both samples.

**Where the saved results come from.** Not established.

- The file for December 2018 was written on 3 April 2026 and holds two objects (`nuT`, `RhoT`)
  that the shipped script does not compute. The script carries what is left of other versions,
  none of it read: a switch for estimating the model, set to off, the name of a file of stored
  parameters, a switch for unconditional forecasts, set to off, and the start of estimation of
  §11.1. The saved draws may come from parameters estimated earlier and stored.
- Other settings, tried with the package, do not give the five saved means together. A sample
  starting in 1960:Q1 gives growth of 0.99 (the mean of two runs), and one to eight quarters
  dropped from the start give between 1.02 and 1.32 at the mode with core PCE inflation at 1.75
  to 1.82. The single-unit-root prior on gives 1.44 at the mode, $\psi$ estimated 0.70, four
  lags 1.05, six lags 1.40. Without hyperpriors the means of two runs are (1.289, 1.832, 4.163,
  1.757, 2.205): half the distance in growth and unemployment, none of it in CPI inflation.
- A chain that hardly moved, as in the third run above, would put the means near the forecast
  at the mode (§12.1), the right direction and size for growth. It cannot be excluded from the
  saved draws, by the batch means just given, and it is not what the shipped script does on
  these data here. It would not account for December 2007, where the conversion is the same
  with such a chain.
- Other data — another download of the series — cannot be tested: [M2] ships one file.

**Consequence.** For the package's tables, none: the inputs of `RisksAndUncertainty` stay the
authors' saved numbers, because the tables of [P2] were computed from them and need them to
the digit (§12.1, §12.2). For the reading of M17 and M18: the differences found there are not
the package's. The package matches the authors' code on the authors' data; neither gives the
inputs of the paper.

## 13. Interface

```julia
fit = fit_bvar(Y; lags = 5,
               sum_of_coefficients = true, single_unit_root = true,   # the two priors of (4.3), (4.4)
               estimate_psi = true, estimate_alpha = false,           # which hyperparameters are estimated
               hyperpriors = true, stationary = Int[])                # variables with prior mean 0 on their own lag
fit.hyperparameters         # (lambda, mu, delta, psi, alpha) at the mode
fit.coefficients, fit.covariance                                      # (5.1) at the mode: B̂ and the mode of Σ

fit.mode, fit.names, fit.curvature                                    # the free hyperparameters; minus the Hessian there (one-sided on a bound, §7.2)
fit.converged

draws = bvar_draws(fit, 20_000; burnin = 5_000, scale = 1, rng)      # §7.3; scale multiplies the step 2.38/√q
draws.coefficients          # k × n × M
draws.covariances           # n × n × M
draws.hyperparameters       # the chain; draws.acceptance its acceptance rate

paths = bvar_forecast(draws, 4; rng)                                  # §8: H × n × M
paths, acceptance = bvar_forecast(fit, 4; draws = 20_000, burnin = 5_000, scale = 1, rng)   # the same, keeping no coefficients

paths = bvar_forecast(draws, 4; rng, condition = weights => target)   # §10: a number, one a draw, or a distribution
```

The weights of a condition are a matrix with one column a variable. Its last `horizon` rows are
the periods of the forecast; rows before them are the last observations of the sample.

`Y` is a matrix with one row a period and one column a variable, already transformed. The
defaults of `fit_bvar` are those of [GLP]; the run of [P2] is
`fit_bvar(Y; lags = 5, single_unit_root = false, estimate_psi = false)`.

Rows of the coefficient matrix: the constant first, then the $n$ coefficients of lag 1, of lag
2, and so on; one column an equation.

## 14. Tests

On simulated data only (`test/test_bvar.jl`, tag `bvar`):

- (5.3)–(5.4) against the identity of §5 at arbitrary $(B,\Sigma)$, with each combination of
  the two artificial-observation priors;
- the same identity with a variable declared stationary under the single-unit-root prior, where
  the shortcut of §5 fails, and with $V_c=10^7$;
- (7.2) against the textbook formulas (5.1) on a well-conditioned problem; shrinkage — $\hat B$
  goes to $b$ as $\lambda$ falls and to least squares as the prior loosens;
- the hyperpriors (6.2), the bounds and what is fixed when a hyperparameter is not estimated;
- the mode: zero gradient in the free hyperparameters, inside the bounds, and no higher point
  on a grid. The same checks run where the search used to fail (§7.2): on random walks and on
  a posterior with two modes. The two rules of the optimiser are tested on functions built to
  break them;
- a mode on a bound (§7.2, §7.3): $\alpha$ on a first-order process estimated with three lags,
  and $\mu$ on white noise with flat hyperpriors. The warning, the mode on the bound exactly, the
  one-sided curvature against a second difference at longer steps, the limit on the proposal,
  and the chain against the posterior integrated on a grid. $\psi$ on its bound with data in
  very small units: the proposal against the slope from the bound, and the chain against the
  exponential that slope gives. Rules 4–6 on functions known in closed form, among them a peak
  just inside a bound, which stays, and a fall from a bound steep enough for the slope to set
  the curvature; no warning where the mode is inside;
- draws of (5.2) with the hyperparameters held still: mean of $B$ and of $\Sigma$, covariance of
  the coefficients of an equation, against their closed forms;
- the sampler: the chain stays inside the bounds, acceptance in a sensible range, and for a
  model with two hyperparameters, integrated on a grid, their posterior means and the standard
  deviation of $\lambda$. With sixteen hyperparameters on their bounds the chain starts inside
  them and moves;
- (8.1): with shocks off the paths are the iterated point forecast; the one-step predictive
  covariance is $\Sigma$; simulating from stored draws and while sampling agree;
- (10.2): the variance of a combination and the gain against the covariance of the path
  written from the companion form; with the coefficients held fixed, the mean and covariance of
  the conditional draws against those of a normal vector given a linear combination;
- conditions: a number, one a draw, a distribution (the combination has its quantiles exactly
  and the draws keep their order); weights that reach into the sample; what is refused;
- what is refused: too few observations, a constant variable, missing values.

The comparisons with [M2] (§12.1, §12.2) are computed locally, on the authors' data. These ship
with [M2] (§11.2) but are series of a commercial provider: neither they nor the scripts that read
them are in this repository. The runs of the authors' code (§12.3) are local too and need MATLAB:
three drivers, run in a copy of [M2] in which nothing is changed. The first step of §10.2, from
the histograms to a skew-t, needs no data and is tested (`test/test_risks.jl`).

## 15. Milestones

These continue the list of [`implementation.md`](implementation.md).

| # | Milestone | Done when |
|---|---|---|
| M15 | The model, its priors and marginal likelihood; the mode of the hyperparameters | tests of §14 on (5.3)–(5.4), (7.2), (6.2) and the mode pass — **done** |
| M16 | The sampler, draws of coefficients, predictive simulation | tests of §14 on the draws, the sampler and (8.1) pass — **done** |
| M17 | The objects of [P2] for December 2018 from the authors' data | correlation and quantiles of §12 within sampling error — **run; spreads and correlations agree, the centre of three forecasts does not (§12.1); the authors' script run on the same data gives the package's numbers, not the saved ones (§12.3)** |
| M18 | Conditional forecasts with a linear restriction; the conversion of the 2007 references | the skew-t parameters of the two references of December 2007 within sampling error — **conditional forecasts done; the conversion run, its references have the authors' shape and lie 0.12 and 0.06 lower (§12.2); the authors' functions give the package's (§12.3)** |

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
- Nocedal, J. and Wright, S. J. (2006). *Numerical Optimization*, 2nd edition. Springer.
- Roberts, G. O., Gelman, A. and Gilks, W. R. (1997). Weak convergence and optimal scaling of
  random walk Metropolis algorithms. *Annals of Applied Probability* 7(1), 110–120.
- Sims, C. A. (1993). A nine-variable probabilistic macroeconomic forecasting model. In *Business
  Cycles, Indicators, and Forecasting*, NBER.
- Waggoner, D. F. and Zha, T. (1999). Conditional forecasts in dynamic multivariate models.
  *Review of Economics and Statistics* 81(4), 639–651.
- **[P2]**, **[M2]**: see the references of [`methodology.md`](methodology.md#15-references).
