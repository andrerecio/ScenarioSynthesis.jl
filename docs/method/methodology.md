# Scenario Synthesis — methodology

Technical specification of the method implemented by `ScenarioSynthesis.jl`. It is the authoritative
reference for the implementation: code follows the formulas here, and where the paper and the MATLAB
replication files disagree, [§11](#11-the-paper-and-the-matlab-code-discrepancies-and-quirks) records
the difference and the position taken.

The package implements two papers by the same authors. Sections 2 to 11 are the method of the
first, *Scenario Synthesis and Macroeconomic Risk* (2025). Sections 12 to 14 are what the second,
*Risks and Uncertainty in Monetary Policy* (2026), does differently — scenarios as the baseline
moved to a point forecast, and two variables at once — with its inputs, its tables and its own
list of discrepancies. A third, *Predictive Concordance for Parameter Optimisation and Mixture
Synthesis* (2026), treats the measure of concordance and the weights in general; it is cited in
sections 3 and 4 next to the first.

Statements that are **not** in the paper — derivations or checks made while writing this document —
are marked *(own derivation)*, *(own note)* or *(own check)*.

## Contents

1. [Sources and notation](#1-sources-and-notation)
2. [Setting](#2-setting)
3. [Predictive concordance: the expected misclassification rate](#3-predictive-concordance-the-expected-misclassification-rate)
4. [Synthesis weights](#4-synthesis-weights)
5. [Distributions: skew-t and quantile matching](#5-distributions-skew-t-and-quantile-matching)
6. [Scenario densities](#6-scenario-densities)
7. [Backstop scenario](#7-backstop-scenario)
8. [Monte Carlo implementation](#8-monte-carlo-implementation)
9. [Multivariate outcomes](#9-multivariate-outcomes)
10. [Case study: inputs and replication targets](#10-case-study-inputs-and-replication-targets)
11. [The paper and the MATLAB code: discrepancies and quirks](#11-the-paper-and-the-matlab-code-discrepancies-and-quirks)
12. [The second paper: scenarios by location shift and several variables](#12-the-second-paper-scenarios-by-location-shift-and-several-variables)
13. [Case study of the second paper: inputs and replication targets](#13-case-study-of-the-second-paper-inputs-and-replication-targets)
14. [The second paper and its code: discrepancies and quirks](#14-the-second-paper-and-its-code-discrepancies-and-quirks)
15. [References](#15-references)

---

## 1. Sources and notation

| Tag | Source | Where |
|---|---|---|
| **[P]** | Adrian, Giannone, Luciani, West (2025), *Scenario Synthesis and Macroeconomic Risk*. arXiv:2505.05193; also Finance and Economics Discussion Series 2025-036, Federal Reserve Board, doi:10.17016/FEDS.2025.036 | [arXiv](https://arxiv.org/abs/2505.05193), with the LaTeX source; [FEDS](https://doi.org/10.17016/FEDS.2025.036) |
| **[M]** | The authors' MATLAB replication files for [P] (`AGLW_CreateDistributions.m`, `AGLW_main.m`, `auxfiles/`) | [Matteo Luciani's MATLAB codes](https://sites.google.com/site/lucianimatteo/matlab-codes), under the title of [P] |
| **[T]** | The Federal Reserve documents the inputs come from: Greenbook Part 1 of 5 Dec 2007, Tealbook A of 7 Dec 2018, Tealbook A of 26 Nov 2019 | federalreserve.gov: [Greenbook, December 2007](https://www.federalreserve.gov/monetarypolicy/files/FOMC20071211gbpt120071205.pdf); [Tealbook A, December 2018](https://www.federalreserve.gov/monetarypolicy/files/FOMC20181219tealbooka20181207.pdf); [Tealbook A, November 2019](https://www.federalreserve.gov/monetarypolicy/files/FOMC20191211tealbooka20191126.pdf) |
| **[H]** | Herbst, Konzem, Scofield (2026), *Alternative Scenarios at the Federal Reserve from 1968 to 2020: Data, Interpretation, and Evaluation*, FEDS 2026-033, doi:10.17016/FEDS.2026.033 — background on the scenarios themselves, **not** a source for the method | [FEDS](https://doi.org/10.17016/FEDS.2026.033) |
| **[P2]** | Adrian, Giannone, Luciani, West (2026), *Risks and Uncertainty in Monetary Policy*. arXiv:2606.16708; also Finance and Economics Discussion Series 2026-061, Federal Reserve Board, doi:10.17016/FEDS.2026.061 | [arXiv](https://arxiv.org/abs/2606.16708), with the LaTeX source; [FEDS](https://doi.org/10.17016/FEDS.2026.061) |
| **[M2]** | The authors' MATLAB replication package for [P2] (`AGLW_Univariate2007.m`, `AGLW_Univariate_v1.m`, `AGLW_Multiivariate_v1.m`, `AGLW_LargeBVAR.m`, `functions/`, `LargeBVAR/results/*.mat`), distributed under CC BY-ND 4.0 | [GitHub](https://github.com/matteoluciani81/RiskAndUncertaintyInMonetaryPolicy---Replication-Files) |
| **[P3]** | Adrian, Giannone, Luciani, West (2026), *Predictive Concordance for Parameter Optimisation and Mixture Synthesis*. arXiv:2606.14382 | [arXiv](https://arxiv.org/abs/2606.14382), with the LaTeX source |

The arXiv and FEDS versions of each paper are the same paper. None of these sources is part of this
repository. The documents cite the papers by section, equation and table, and the authors' code by
file and function, as published at the addresses above; the package contains none of that code and
adapts none from [M2]. [P2] and [M2] are sources from
[§12](#12-the-second-paper-scenarios-by-location-shift-and-several-variables) on; sections 2 to 11
follow [P], with [P3] beside it in sections 3 and 4, and a default or a table there is never taken
from [P2].

[P3] treats the expected misclassification rate as a measure of concordance between a reference
and the members of any parametrised family, the mixture (2.1) being its main case. Its theory of
the measure and of the weights is that of [P]: its §2 and App. A correspond to
[§3](#3-predictive-concordance-the-expected-misclassification-rate), its §3, §4.1–4.3 and
Apps. B–C to [§4](#4-synthesis-weights), and its §4.4 to
[§8](#8-monte-carlo-implementation). It adds the second-order expansion of
[§3.3](#33-relation-to-kullbackleibler-divergence). Its example, on the Tealbook of December 2020,
is not a case study of the package: no input, default or table is taken from it.

Equation numbers of [P] are cited as "[P, eqn. (k)]": (1) scenario mixture, (2) entropic tilting,
(3) EMR, (4) EMR of the mixture, (5) objective function.

Notation:

| Symbol | Meaning |
|---|---|
| $y$ | outcome, scalar or vector (in the case study: one-year-ahead real GDP growth) |
| $p(y)$ | **reference** predictive density, from a statistical model (e.g. Growth-at-Risk) |
| $p_0(y)$ | **baseline** density from the policy analysis |
| $p_j(y)$ | density of **alternative scenario** $\mathcal S_j$; $\mathcal S_0$ denotes the baseline |
| $\alpha=(\alpha_0,\dots,\alpha_J)'$ | mixture probabilities (synthesis weights) |
| $f(y\mid\alpha)$ | scenario mixture (the *synthesis*) |
| $\pi_{pf}(\alpha)$ | expected misclassification rate (EMR) between $p$ and $f(\cdot\mid\alpha)$ |
| $\hat\alpha$, $\alpha^*$ | maximum-likelihood weights; posterior-mode weights |
| $s(y)$, $m_j$, $\tau_j$ | scenario scores, target scores, tilting vector |
| $n$ | Monte Carlo sample size |
| $w_j^i$, $u_j^i$ | normalised importance weight / tilting weight of scenario $j$ at draw $y^i$ |

**Index convention** ([P, §2.2]): baseline $j=0$; alternative scenarios from the policy setting
$j=1,\dots,J-1$; synthetic backstop $j=J$. The mixture has $J+1$ components. Where a formula depends on
the number of components and the analysis may be run without a backstop, this document writes $K$ for
that number.

---

## 2. Setting

Four ingredients ([P, §2.1]):

- a **baseline** predictive density $p_0(y)$, produced by a policy-based analysis;
- a set of **alternative scenarios** $\mathcal S_j$, each generating a predictive density $p_j(y)$ —
  hypothetical "what-if" perturbations to be assessed relative to the baseline;
- the baseline is a given forecast, not a hypothetical scenario, but is indexed as $\mathcal S_0$;
- a **reference** predictive density $p(y)$ from a statistical model.

The goal is to quantify how close each scenario, and the scenario set as a whole, is to the reference,
and to rank scenarios on that basis.

**Scenario mixture.** The scenario densities are treated as information to be pooled. Under Bayesian
predictive synthesis (BPS), in its mixture form, a valid predictive analysis is the linear pool

$$
f(y\mid\alpha)=\sum_{j=0}^{J}\alpha_j\,p_j(y),\qquad \alpha_j\ge 0,\quad \sum_{j=0}^{J}\alpha_j=1. \tag{2.1}
$$

([P, eqn. (1)].) The weight $\alpha_j$ quantifies how concordant $\mathcal S_j$ is with the reference
*relative to the other scenarios in the set*; it is not an absolute probability that the scenario
occurs.

**Scenario-set incompleteness.** It may be that the baseline and all alternatives are discordant with
the reference — the analogue of model-set incompleteness in Bayesian econometrics. BPS handles it by
extending the set with one more density, a **backstop** ([§7](#7-backstop-scenario)).

**Partially specified scenarios.** Scenario densities are typically not fully given: a scenario
supplies a point forecast, possibly a few percentiles. Since scenarios are perturbations of the
baseline, $p_j$ is taken as the density closest to $p_0$ that is consistent with the partial
information ([§6](#6-scenario-densities)).

*(Own note.)* A useful special case for testing: if the reference is itself a mixture of the
components, $p=\sum_ja_jp_j$, then $\alpha=a$ gives $\pi_{pf}=0.5$, the global maximum, so the
maximum-likelihood weights must return $a$.

---

## 3. Predictive concordance: the expected misclassification rate

### 3.1 Definition

Take two densities $p$ and $f$ with common support. Draw $y$ from one of them with probability one
half each, without disclosing which. Let $H_p$: $y\sim p$ and $H_f$: $y\sim f$. The posterior
probabilities are $\Pr(H_p\mid y)=p(y)/\{p(y)+f(y)\}$ and $\Pr(H_f\mid y)=1-\Pr(H_p\mid y)$. If the draw
actually comes from $p$, the expected posterior probability wrongly placed on $H_f$ is

$$
\pi_{pf}\equiv E\!\left[\Pr(H_f\mid y)\mid H_p\right]=\int\frac{f(y)\,p(y)}{f(y)+p(y)}\,dy. \tag{3.1}
$$

([P, eqn. (3)].) This is the **expected misclassification rate** (EMR): the error rate, $1-$ accuracy,
of the classifier that assigns $y$ to $H_f$ with probability $\Pr(H_f\mid y)$, which [P] calls the
optimal Bayesian classifier; by the symmetry of (3.1) the rate is the same whichever density the draw
comes from. The higher it is, the harder the two are to tell apart, i.e. the more concordant they
are. Choosing $f$ to maximise $\pi_{pf}$ under constraints is the optimal decision under the utility
$\Pr(H_f\mid y)$ when $y\sim p$.

*(Own note.)* It is not the smallest error rate. The classifier that picks the more probable
hypothesis errs with probability $\tfrac12\int\min\{p(y),f(y)\}\,dy$, one half of one minus the
total variation distance, and since $\tfrac12\min\{p,f\}\le pf/(p+f)\le\min\{p,f\}$ that rate lies
between $\pi_{pf}/2$ and $\pi_{pf}$. For $N(0,1)$ and $N(1,1)$, $\pi_{pf}=0.398$ and the smallest
error rate is $\Phi(-\tfrac12)=0.309$. The EMR is read as a measure of concordance, not as the
accuracy of the best test.

### 3.2 Properties

- **Symmetry.** $\pi_{pf}=\pi_{fp}$: the integrand is symmetric in $p$ and $f$. No direction has to be
  chosen, unlike with Kullback–Leibler divergence.
- **Ratio form.** With $r(y)=f(y)/p(y)$,

  $$
  \pi_{pf}=E_p\!\left[\frac{r(y)}{1+r(y)}\right],\qquad E_p[r(y)]=1. \tag{3.2}
  $$

- **Range.** $\pi_{pf}\in(0,\,0.5]$, with $\pi_{pf}=0.5$ if and only if $f\equiv p$. Proof: $r/(1+r)$ is
  concave on $r>0$, so by Jensen $\pi_{pf}\le E_p[r]/(1+E_p[r])=1/2$, with equality iff $r\equiv 1$.
- **Always defined.** The integrand is bounded, so EMR exists whatever the tails; KL divergences can
  be infinite (e.g. Gaussian $f$ against a log-$t$ reference).
- **It is an $f$-divergence in disguise** *(own derivation)*. Since
  $\tfrac14(p+f)-\tfrac{pf}{p+f}=\tfrac{(p-f)^2}{4(p+f)}$,

  $$
  0.5-\pi_{pf}=\frac14\int\frac{\{p(y)-f(y)\}^2}{p(y)+f(y)}\,dy, \tag{3.3}
  $$

  one quarter of the triangular discrimination (Vincze–Le Cam distance) between $p$ and $f$. The
  standard bounds for that distance in terms of total variation $\mathrm{TV}=\tfrac12\int|p-f|$ give

  $$
  \tfrac12\,\mathrm{TV}^2\ \le\ 0.5-\pi_{pf}\ \le\ \tfrac12\,\mathrm{TV}. \tag{3.4}
  $$

  So $0.5-\pi_{pf}$ is a proper statistical distance: zero only for identical densities, and $0.5$ for
  densities with disjoint supports.

### 3.3 Relation to Kullback–Leibler divergence

With $k(y)=\log\{p(y)/f(y)\}$ and $\eta(k)=1/(1+e^{k})$, $\pi_{pf}=E_p\big[\eta(k(y))\big]$ and
$E_p[k(y)]=\mathrm{KL}(p\Vert f)$, the divergence of $f$ from $p$. When the KL divergences are finite
([P, §4.2, App. A]; [P3, §2.2, App. A]):

- delta approximation: $\pi_{pf}\approx 1/\{1+\exp(\kappa_{pf})\}$, where
  $\kappa_{pf}=\min\{\mathrm{KL}(p\Vert f),\mathrm{KL}(f\Vert p)\}$ is the symmetrisation that EMR induces;
- second-order expansion ([P3, §2.2]): with $\ddot\eta(k)=\eta(k)\{1-\eta(k)\}\{1-2\eta(k)\}$,
  $\pi_{pf}\approx\eta\{\mathrm{KL}(p\Vert f)\}+\tfrac12\,\ddot\eta\{\mathrm{KL}(p\Vert f)\}\,\mathrm{Var}_p[k(y)]$.
  The correction is not negative, since $\ddot\eta\ge 0$ for $k\ge 0$, and [P3] reads it as an
  approximate lower bound $\pi_{pf}\ge\eta\{\mathrm{KL}(p\Vert f)\}$. In the example of
  [§3.4](#34-effective-sample-size) at $a=1$, where $k(y)\sim N(\tfrac12,1)$ under $p$,
  $\pi_{pf}=0.398$; the expansion gives 0.406, the delta approximation 0.378 *(own check)*;
- in many practical cases this is also a lower bound, $\pi_{pf}\ge 1/\{1+\exp(\kappa_{pf})\}$. It is
  proved when the distribution of $k(y)$ under $p$ is continuous, symmetric and unimodal with positive
  mean (via normal scale mixtures), and conjectured when that distribution is unimodal with
  $\Pr[k>0]>0.5$ and left tail no heavier than the right. It does not extend to cases where the mean
  of $k$ does not exist or its distribution is irregular. Where the bound holds,
  $\kappa_{pf}\le\log\{(1-\pi_{pf})/\pi_{pf}\}$;
- first-order expansion at $k=0$: $\eta(k)\approx(2-k)/4$, an exact lower bound for $k\ge 0$ and an
  exact upper bound for $k\le 0$; it is also the second-order one, since $\ddot\eta(0)=0$ ([P3, §2.2]).
  For $|k|\le 0.5$ the absolute error is at most 0.0025 and the relative error below 0.68%
  *(own check; [P, App. A.2] and [P3, §2.2] give 0.68% as the absolute error)*; hence
  $\pi_{pf}\approx(2-\kappa_{pf})/4$ under close concordance.

So maximising EMR is approximately minimising a symmetrised KL divergence, but EMR averages the
*bounded* function $1/\{1+p/f\}$ whereas KL averages the *unbounded* $\log(p/f)$ and depends heavily
on the tails. KL-optimal mixtures are typically sparser, favouring one or a few scenarios more
aggressively; EMR is more conservative in discounting scenarios that are less, but not extremely less,
concordant.

### 3.4 Effective sample size

The second concordance measure reported is the importance-sampling **effective sample size**, with
the reference as proposal. In population terms *(own derivation; [P] gives the sample form (8.2))*:

$$
\mathrm{ESS}=\frac{\big(E_p[r]\big)^2}{E_p[r^2]}=\frac{1}{1+\chi^2(f\Vert p)}\in[0,1], \tag{3.5}
$$

reported as a percentage. For the synthesis, $100-\mathrm{ESS}\%$ is "an absolute measure of scenario
set incompleteness relative to the reference" ([P, §6.4]). EMR is the optimisation objective; ESS is
easier to read.

**Worked example** ([P, App. A.3]; [P3, §2.2]): $p=N(0,1)$, $f=N(a,1)$, $a\ge 0$. Then
$\mathrm{KL}(p\Vert f)=\mathrm{KL}(f\Vert p)=\kappa_{pf}=a^2/2$ and, from (3.5),
$\mathrm{ESS}=e^{-a^2}=e^{-2\kappa_{pf}}$ *(own derivation; [P3] equates $e^{-a^2}$ to
$\exp\{-\mathrm{KL}(p\Vert f)^2\}$, a slip)*, i.e. 36.8% at $a=1$. [P] reports, from a simulation with
$n=10^6$, that for $a\le 1$ ESS is at least about 40% and $\pi_{pf}\ge 0.40$, roughly linear in ESS up
to 0.5; and, as a rule of thumb, $\pi_{pf}\ge 0.4$ unless $f$ and $p$ are substantially discordant.
[P3] repeats both statements. At $a=1$, by quadrature *(own check)*: $\pi_{pf}=0.398$, between the
KL lower bound $1/(1+e^{1/2})=0.378$ and $0.5$; and $0.5-\pi_{pf}=0.102\in[0.073,\,0.192]$ as (3.4)
requires with $\mathrm{TV}=2\Phi(a/2)-1$. This example is a unit test with closed-form answers.

### 3.5 Per-scenario concordance

For each component alone, $\pi_j^*\equiv\pi_{pf}$ computed with $f=p_j$ (i.e. $\alpha=e_j$), and likewise
its ESS. These are the "$\pi_j^*$" and "IS$_j$%" columns of the result tables. A scenario can be more
concordant with the reference than the baseline is.

---

## 4. Synthesis weights

### 4.1 Objective

Applying [§3](#3-predictive-concordance-the-expected-misclassification-rate) to the mixture (2.1)
([P, eqn. (4)]):

$$
\pi_{pf}(\alpha)=\int\frac{f(y\mid\alpha)\,p(y)}{f(y\mid\alpha)+p(y)}\,dy. \tag{4.1}
$$

The weights maximise ([P, eqn. (5)])

$$
\lambda(\alpha)=\log\pi_{pf}(\alpha)+\epsilon\sum_{j=0}^{J}\log\alpha_j
\qquad\text{subject to}\quad \alpha_j>0,\quad \sum_{j=0}^{J}\alpha_j=1, \tag{4.2}
$$

optionally with the **modal-baseline** constraint

$$
\alpha_0\ge\alpha_j\qquad(j=1,\dots,J). \tag{4.3}
$$

- $\epsilon=0$: **maximum-likelihood** weights $\hat\alpha$, with $\hat\pi_{pf}=\pi_{pf}(\hat\alpha)$.
- $\epsilon>0$: **posterior mode** $\alpha^*$.
- (4.3) is "consistent with the view that the baseline is the modal scenario". ([H] documents that
  Federal Reserve staff have consistently described the baseline as the modal, most likely
  projection, and the scenarios as shorter, single-model illustrations of risks around it.) It
  multiplies the prior by an indicator and does not affect convexity. It is imposed in all results of [P] (it applies to
  the backstop too); running with and without is of interest.

A low maximised EMR says that neither the scenarios nor their mixture are concordant with the
reference. The weight on the backstop is additional information on incompleteness.

*(Own note.)* **Without a baseline.** A scenario set may have no central projection among its
members. The mixture (2.1) is then over the scenarios alone,
$f(y\mid\alpha)=\sum_{j=1}^{J}\alpha_j\,p_j(y)$, and (4.2) is maximised without (4.3), which has
nothing to refer to. Nothing else in the objective sets a component apart: the weights are those
of (4.2) without (4.3) for the same densities, whichever of them is called the baseline, and do
not depend on their order. What [P] builds from $p_0$ is not available. The scenarios must come
as densities ([§6.1](#61-fully-specified-density)), since the tilt of
[§6.2](#62-partial-information-entropic-tilting) and the shift of
[§12.2](#122-scenario-densities-by-location-shift) start from $p_0$; there is no backstop
([§7](#7-backstop-scenario)), which is a tilt of $p_0$; and no effective sample size relative
to the baseline, the ET% of the tables. Brignone et al. (2026) apply the method in this way to
the three scenarios of the Bank of England's Monetary Policy Report of April 2026, which had no
central projection: they remove the constraint that the central projection has a weakly higher
weight than the scenarios. In the package: `synthesize(reference, scenarios)`.

### 4.2 Bayesian foundation

**EMR is a likelihood.** Let $y\sim p$ and let $z\mid y,\alpha\sim\text{Bernoulli}\big(f(y\mid\alpha)/\{p(y)+f(y\mid\alpha)\}\big)$.
Then $p(z=1,y\mid\alpha)=f(y\mid\alpha)p(y)/\{p(y)+f(y\mid\alpha)\}$, and observing $z=1$ but not $y$
gives $p(z=1\mid\alpha)=\pi_{pf}(\alpha)$. So $\pi_{pf}(\alpha)$ is the likelihood of $\alpha$ from the
hypothetical observation "a draw from the reference was classified as coming from the synthesis under
a 50:50 prior", and the EMR maximiser $\hat\alpha$ is the MLE.

**The MLE is sparse and unstable.** Maximising over the simplex typically puts some $\hat\alpha_j$ at
zero, as with $\ell_1$ shrinkage. That sparsity is not a genuine feature: with two very similar
scenario densities one gets zero and the other does not, and a very small change in any density flips
the pattern, while the mixture $f(y\mid\hat\alpha)$ is almost unchanged. A uniform prior on $\alpha$
favours overly sparse solutions when the likelihood has modes on the boundary.

**Prior.** $\alpha\sim\mathrm{Dir}(a)$ has density $\propto\prod_j\alpha_j^{a_j-1}$; with $a=\sum_ja_j$,
means $a_j/a$ and joint mode $\max\{0,(a_j-1)/(a-J-1)\}$. Taking $a_j=1+\epsilon$ for a very small
$\epsilon>0$ is "minimally informative" subject to a positive prior mode on each scenario; prior mode
and mean are both $1/(J+1)$. The log posterior is then (4.2) up to a constant. The prior is zero on the
boundary, so the posterior is unimodal with all $\alpha_j^*>0$, and similar scenarios receive similar
weights. (Scenario-specific $a_j=1+\epsilon_j$ would favour scenarios differentially; not used.)

### 4.3 Choice of $\epsilon$

[P, App. B] calibrates $\epsilon$ by analogy with multinomial sampling. One draw from the baseline would
update the Dirichlet parameter by $+1$ in one element. For a fractional observation of size $x$ the
posterior is $\mathrm{Dir}(\mathbf 1(1+\epsilon)+x\,e_0)$, with mode $(\epsilon+x)/\{K\epsilon+x\}$ on the
baseline and $\epsilon/\{K\epsilon+x\}$ on each other component ($K=J+1$). Requiring the latter to stay
above a fraction $\phi$ of the prior mode $1/K$ gives $\epsilon\ge c\,x/K$ with $c=\phi/(1-\phi)$, a
lower bound on the reduction from prior to posterior odds. The choices $x=0.01$, $c=0.5$ give the
default

$$
\epsilon=\frac{0.005}{K},\qquad K=J+1=\text{number of mixture components}. \tag{4.4}
$$

The scaling in $1/K$ matters; the constant can move somewhat with little effect.

### 4.4 Derivatives and uniqueness

Let $\mathbf p(y)=(p_0(y),\dots,p_J(y))'$, so $f(y\mid\alpha)=\alpha'\mathbf p(y)$. Then ([P, App. C])

$$
\nabla\pi_{pf}(\alpha)=\int\mathbf p(y)\,\frac{p(y)^2}{\{p(y)+f(y\mid\alpha)\}^2}\,dy,\qquad
\nabla^2\pi_{pf}(\alpha)=-2\int\mathbf p(y)\mathbf p(y)'\,\frac{p(y)^2}{\{p(y)+f(y\mid\alpha)\}^3}\,dy. \tag{4.5}
$$

In ratio form, with $\mathbf r(y)=\mathbf p(y)/p(y)$ and $r(y)=\alpha'\mathbf r(y)$:

$$
\pi_{pf}=E_p\!\left[\frac{r}{1+r}\right],\qquad
\nabla\pi_{pf}=E_p\!\left[\frac{\mathbf r}{(1+r)^2}\right],\qquad
\nabla^2\pi_{pf}=-2\,E_p\!\left[\frac{\mathbf r\mathbf r'}{(1+r)^3}\right]. \tag{4.6}
$$

The Hessian is $-2$ times a positively weighted average of rank-one matrices; it is full rank and
negative definite (for continuous $y$, or discrete $y$ with at least $J+2$ support points), provided
the $p_j$ are linearly independent. So maximising $\pi_{pf}$ over the simplex is a convex problem with
a unique solution; the prior penalty and the constraint (4.3) preserve this. **The optimum is unique**
for every $\epsilon\ge 0$ (for $\epsilon=0$ linear independence of the components guarantees it;
dependent components can have a continuum of optima, though not always — see
[§6.4](#64-redundant-scenarios)).

*(Own derivation.)* The derivatives of the objective (4.2), needed by a Newton or interior-point
solver, are

$$
\nabla\lambda=\frac{\nabla\pi_{pf}}{\pi_{pf}}+\epsilon\,\alpha^{-1},\qquad
\nabla^2\lambda=\frac{\nabla^2\pi_{pf}}{\pi_{pf}}-\frac{\nabla\pi_{pf}\nabla\pi_{pf}'}{\pi_{pf}^2}-\epsilon\,\mathrm{diag}(\alpha^{-2}), \tag{4.7}
$$

with $\alpha^{-1}$ and $\alpha^{-2}$ elementwise. [P] and [M] use MATLAB's `fmincon` (default
interior-point algorithm), with numerical derivatives.

### 4.5 A lower bound on the weights

*(Own derivation.)* Let $g_j=\partial\log\pi_{pf}/\partial\alpha_j>0$ and let $\lambda_0$, $\mu_j\ge 0$ be
the multipliers of $\sum\alpha_j=1$ and of $\alpha_j-\alpha_0\le 0$. Stationarity of (4.2)–(4.3) reads
$g_j+\epsilon/\alpha_j=\lambda_0+\mu_j$ for $j\ge 1$ and $g_0+\epsilon/\alpha_0=\lambda_0-\sum_j\mu_j$.
Multiplying by $\alpha_j$, summing, and using complementary slackness $\mu_j(\alpha_0-\alpha_j)=0$:

$$
\lambda_0=\sum_j\alpha_j g_j+K\epsilon,\qquad
\sum_j\alpha_j g_j=\frac{E_p[r/(1+r)^2]}{E_p[r/(1+r)]}\in(0,1].
$$

A component whose modal constraint is slack has $\alpha_j=\epsilon/(\lambda_0-g_j)\ge\epsilon/\lambda_0$;
one whose constraint binds equals $\alpha_0\ge 1/K$. Therefore

$$
\min_j\alpha_j^*\ \ge\ \frac{\epsilon}{1+K\epsilon}. \tag{4.8}
$$

Under close concordance $\sum_j\alpha_jg_j\approx 1/2$ and the floor is about $2\epsilon$. Both
identities are free tests of an optimiser, and (4.8) is a consistency check on reported weights.

Two further remarks *(own notes, from the implementation)*. A weight well above the floor need not be
"supported": $\alpha_j=\epsilon/(\lambda_0-g_j)$ is of order $\epsilon$ only when $g_j$ is clearly
below $\lambda_0$. When $g_j=\lambda_0$ at $\epsilon=0$ — a component that adds nothing because the
reference is exactly a mixture of the others — the weight shrinks like $\sqrt\epsilon$ instead. And at
$\epsilon=0$ the one-sided condition $g_j\le\lambda_0$ for a component at zero can fail numerically
without the solution being wrong: where the reference has almost no mass, $\pi_{pf}$ bends so sharply
at $\alpha_j=0$ that the optimal weight is positive but immeasurably small.

---

## 5. Distributions: skew-t and quantile matching

In the case study the reference and the baseline are skew-$t$ densities fitted to a few published
percentiles.

### 5.1 The skew-t distribution

The Azzalini–Capitanio (2003) skew-$t$, $Y\sim\mathrm{ST}(\xi,\omega,\alpha,\nu)$ with location $\xi$,
scale $\omega>0$, shape (skewness) $\alpha$ and degrees of freedom $\nu>0$, has density

$$
f_{ST}(y)=\frac{2}{\omega}\;t_\nu(z)\;T_{\nu+1}\!\left(\alpha z\sqrt{\frac{\nu+1}{\nu+z^2}}\right),\qquad z=\frac{y-\xi}{\omega}, \tag{5.1}
$$

where $t_\nu$ and $T_\nu$ are the standard Student-$t$ density and c.d.f. $\alpha=0$ gives the
Student-$t$; $\nu\to\infty$ gives the skew-normal $2\,\phi(z)\Phi(\alpha z)/\omega$. [P] reports the
parameters as (lc, sc, sk, df). (The symbol $\alpha$ for the shape is used only in this section; it is
unrelated to the mixture weights.)

**Stochastic representation.** With $\delta=\alpha/\sqrt{1+\alpha^2}$, $U_0,U_1\sim N(0,1)$ and
$V\sim\chi^2_\nu/\nu$, all independent,

$$
Z=\delta\,|U_0|+\sqrt{1-\delta^2}\,U_1,\qquad Y=\xi+\omega\,\frac{Z}{\sqrt V}. \tag{5.2}
$$

This gives exact, fast sampling. [M] samples instead by inverting the c.d.f. at uniform draws.

**Distribution function.** Let $(X_0,X_1)$ be bivariate Student-$t$ with $\nu$ degrees of freedom, zero
location and correlation $-\delta$. Then

$$
F_{ST}(y)=2\,\Pr(X_0\le 0,\ X_1\le z). \tag{5.3}
$$

This is how [M] evaluates the c.d.f. (`pmskt` → `mvtcdf`). A one-dimensional form that avoids the
bivariate c.d.f. *(not in [P] or [M]; verified numerically against integration of (5.1) for
$\nu\in\{3,5.5,14.3,30\}$ and shapes of both signs, agreement to $10^{-8}$)* is, for $z\le 0$,

$$
F_{ST}(y)=\frac1\pi\int_{\arctan\alpha}^{\pi/2}\left(1+\frac{z^2}{\nu\cos^2\theta}\right)^{-\nu/2}d\theta,\qquad
F_{ST}(y;\alpha)=1-F_{ST}(-y;-\alpha)\ \text{ for } z>0\ \ (\xi=0). \tag{5.4}
$$

The integrand is positive and bounded on a finite interval, so both tails are computed without
cancellation, for any real $\nu>0$; as $\nu\to\infty$ it becomes the Owen-$T$ form of the skew-normal
c.d.f. At the location, $F_{ST}(\xi)=\tfrac12-\arctan(\alpha)/\pi$ exactly.

**Quantile function.** No closed form. [M] starts from a Cornish–Fisher expansion using the first four
cumulants (computed with $\max(\nu,5)$ so that they exist) and iterates Newton,
$x\leftarrow x-\{F_{ST}(x)-u\}/f_{ST}(x)$, until the relative step is below $10^{-6}$. Iterates are
clamped to the quantiles of the two limiting cases $\alpha\to\pm\infty$ (half-$t$):
$T_\nu^{-1}(u/2)\le x\le T_\nu^{-1}\big((1+u)/2\big)$ in standardised units.

**Cumulants** (standardised $\xi=0$, $\omega=1$; need $\nu$ larger than the order). With
$b_\nu=\sqrt{\nu/\pi}\;\Gamma\!\big(\tfrac{\nu-1}{2}\big)/\Gamma\!\big(\tfrac{\nu}{2}\big)$ and $\mu_z=\delta\,b_\nu$:

$$
\begin{aligned}
\kappa_1&=\mu_z,\qquad \kappa_2=\frac{\nu}{\nu-2}-\mu_z^2,\qquad
\kappa_3=\mu_z\left[\frac{\nu(3-\delta^2)}{\nu-3}-\frac{3\nu}{\nu-2}+2\mu_z^2\right],\\
\kappa_4&=\frac{3\nu^2}{(\nu-2)(\nu-4)}-\frac{4\mu_z^2\,\nu(3-\delta^2)}{\nu-3}+\frac{6\mu_z^2\,\nu}{\nu-2}-3\mu_z^4-3\kappa_2^2 .
\end{aligned} \tag{5.5}
$$

For general $(\xi,\omega)$: $\kappa_1\mapsto\xi+\omega\kappa_1$ and $\kappa_r\mapsto\omega^r\kappa_r$ for
$r\ge 2$. Reference values quoted in the [M] docstrings, usable as tests:
`(ξ,ω,α,ν)=(10,2,−8,5.2)` → `(8.1310, 3.0070, −12.2242, 144.2662)`;
`(0,1,0,5)` → `(0, 1.6667, 0, 16.6667)`; `(0,1,3,5)` → `(0.9003, 0.8561, 1.6846, 11.9140)`;
`(0,1,9,5)` → `(0.9432, 0.7770, 1.7070, 11.8093)`.

### 5.2 Quantile-matching fit

Given probability levels $\tau_1<\dots<\tau_m$ and target quantiles $q_1,\dots,q_m$, the parameters
$\theta=(\xi,\omega,\alpha,\nu)$ minimise the squared distance between target and fitted quantiles
(following Adrian, Boyarchenko and Giannone, 2019):

$$
\hat\theta=\arg\min_{\theta\in\Theta}\ \sum_{k=1}^{m}\big\{q_k-Q_{ST}(\tau_k;\theta)\big\}^2. \tag{5.6}
$$

Settings in [M] (`AGLW_CreateDistributions.m`, bounded nonlinear least squares):

| | $\xi$ | $\omega$ | $\alpha$ | $\nu$ |
|---|---|---|---|---|
| Bounds $\Theta$ | $[-20,20]$ | $[0.01,50]$ | $[-30,30]$ | $[1,50]$ |
| Start | median $q_{(\tau=0.5)}$ | $(q_{hi}-q_{lo})/\{\Phi^{-1}(\tau_{hi})-\Phi^{-1}(\tau_{lo})\}$ | $0$ | $30$ |

where $(lo,hi)$ are the percentiles on either side of the median (P25/P75 or P15/P85).

| Density | Input | Free parameters |
|---|---|---|
| Reference | five percentiles (P10, P25, P50, P75, P90 or P5, P15, P50, P85, P95) | all four |
| Baseline | P15, P50, P85: the Tealbook point forecast taken as the median, and the bounds of the 70% interval | $\xi,\omega,\alpha$; $\nu=50$ fixed |

$\nu=50$ "allows some modest tail-weight beyond normal but effectively represents a close to normal
distribution". With $\nu$ fixed the baseline fit has three parameters and three targets: it is exactly
identified. For a symmetric interval the solution is closed-form *(own derivation, checked
numerically)*: $\xi=P50$, $\alpha=0$ and

$$
\hat\omega=\frac{P85-P15}{2\,T_{50}^{-1}(0.85)},\qquad T_{50}^{-1}(0.85)=1.0473, \tag{5.7}
$$

which gives $\omega=1.146$ for Dec 2007 (published 1.1). The Dec 2018 interval is asymmetric and the
fit is a right-skewed density (published $(1.2, 1.9, 2.1, 50)$).

**Identification** *(own note, revised after implementing the fit)*. With five percentiles and four
parameters the fit is nearly exact, and how well the tails are determined depends on the precision
of the percentiles. The profile of the fit over $\nu$ (best fit for each fixed $\nu$) shows:

- *Outlook-at-Risk references* (percentiles to two decimals): a sharp minimum, with a
  root-mean-square residual of 0.001 at $\hat\nu=3.39$ (Dec 2007), $3.04$ (Dec 2018) and $3.00$
  (Dec 2019), against 0.014–0.019 at the neighbouring grid values $\nu=3$ or $4$ and 0.04–0.08
  at $\nu=2$ or $6$. The degrees of freedom are identified to a few tenths.
- *Tealbook reference* (percentiles to one decimal): the residual falls monotonically as
  $\nu$ grows and the fit ends at the upper bound $\nu=50$ "as a result of the optimization
  process" ([P, §6.2]); every $\nu\ge8$ fits within the rounding of the data. This is the weakly
  identified case.

The fitted parameters agree with all five rows of [P, Table 3] to the printed decimal
([§10.5](#105-check-of-table-4-by-deterministic-quadrature)). They should still not be expected to
reproduce to several decimals across optimisers; replication is judged on the fitted quantiles and
on downstream results. Near $\alpha=0$ the shape is itself weakly identified: it acts on the
quantiles like a shift of location, their asymmetry growing with $\alpha^3$, so symmetric
percentiles are fitted to machine precision by any $|\alpha|\lesssim10^{-5}$; the implementation
returns $\alpha=0$ in that case.

---

## 6. Scenario densities

### 6.1 Fully specified density

If $p_j$ is completely specified and can be evaluated, it is used directly ([P, App. D, step 3(a)]).
As a scenario is specified by more and more percentiles, the analysis approaches this case, which is
also the setting where scenarios are forecast distributions from alternative models.

### 6.2 Partial information: entropic tilting

**Setup** ([P, §3]). The scenario provides only $m_j=E[s(y)\mid\mathcal S_j]$ for a $q$-vector of
**scenario scores** $s(y)$; $m_j$ is the **target score**. (Scores could be scenario-specific; [P] uses
the same $s$ and $q$ for all scenarios.) A point forecast taken as a mean constrains the expected value
directly; taken as a median it is the expectation of an indicator; likewise for other percentiles.
$p_j$ is the density closest to the baseline in Kullback–Leibler divergence among those satisfying the
constraint:

$$
p_j=\arg\min_{g}\ \mathrm{KL}(g\Vert p_0)\quad\text{s.t.}\quad\int s(y)\,g(y)\,dy=m_j. \tag{6.1}
$$

**Solution** (entropic tilting, ET; [P, eqn. (2)]):

$$
p_j(y)=k_j\,\exp\{\tau_j's(y)\}\,p_0(y),\qquad k_j^{-1}=\int\exp\{\tau_j's(y)\}\,p_0(y)\,dy, \tag{6.2}
$$

with $\tau_j$ the (provably unique) **tilting vector** solving

$$
0=\int\{s(y)-m_j\}\,\exp\{\tau_j's(y)\}\,p_0(y)\,dy, \tag{6.3}
$$

"typically efficiently solved using simple Newton–Raphson".

**Newton iteration** (as implemented in [M]). On a weighted sample $\{x^i,v^i\}$ from the baseline, with
$g^i=s(x^i)-m_j$, (6.3) is the first-order condition of minimising the convex function
$\sum_i v^i\exp(\tau'g^i)$:

$$
h(\tau)=\sum_i v^i e^{\tau'g^i}g^i,\qquad H(\tau)=\sum_i v^i e^{\tau'g^i}g^ig^{i\prime},\qquad
\tau\leftarrow\tau-H(\tau)^{-1}h(\tau), \tag{6.4}
$$

started at $\tau=0$. [M] runs exactly 20 iterations with no convergence test. *(Own check.)* With
indicator scores the minimiser on the sample is (6.6) with the share of the baseline draws in each
region in place of $P_0(R_k)$; twenty iterations reach it to $10^{-14}$ in the hardest cases of
[P] (the tilt with ET-ESS 0.6% and a three-percentile backstop, Dec 2018).

**The same iteration on integrals** *(own derivation; as built)*. When the baseline density is
known, no sample is needed. With $g(y)=s(y)-m_j$, (6.3) is the first-order condition of minimising

$$
K(\tau)=\log\int e^{\tau'g(y)}\,p_0(y)\,dy,\qquad
\nabla K(\tau)=E_\tau[g],\qquad \nabla^2K(\tau)=\operatorname{Cov}_\tau(s), \tag{6.4a}
$$

where $E_\tau$ is the expectation under the density tilted by $\tau$. $K$ is the cumulant generating
function of $g$ under the baseline: convex, and strictly so unless the scores are linearly
dependent, which is why $\tau_j$ is unique. Newton's method on $K$ — rather than on its exponential,
as in (6.4) — has the covariance of the scores as its Hessian, and the minimum is the divergence
itself: $\mathrm{KL}(p_j\Vert p_0)=-K(\tau_j)$. The integrals are computed by adaptive quadrature of
the baseline density; the step is halved until $K$ decreases and the candidate lies where $K$ is
finite (see [§6.3](#63-other-partial-information)); the iteration stops when every target is met
to $10^{-10}$ standard deviations of its score. For indicator scores the result is (6.6) to
rounding error; for a mean on a normal baseline it is the location shift $\tau=(m_j-\mu_0)/\sigma_0^2$.

**ET weights and their ESS.** $u_j(y)\propto p_j(y)/p_0(y)=\exp\{\tau_j's(y)\}$ are the **ET weights**:
tilting is importance sampling with the baseline as proposal and the scenario as target. The effective
sample size of the $u_j$ measures how concordant the scenario's constraints are with the baseline, on
an interpretable scale closely related to the minimised KL divergence. A very low value signals a
scenario so discordant with the baseline that it "might better be considered separately and its full
distribution directly assessed".

**Percentile scores.** The two cases of the case study ([M]: `q`):

| Case | Scores $s(y)$ | Targets $m_j$ |
|---|---|---|
| median only (`q=1`; [P, §6.3–6.4]) | $\mathbb 1\{y\le P50_j\}$ | $0.5$ |
| three percentiles (`q=3`; [P, §6.5]) | $\mathbb 1\{y\le P15_j\}$, $\mathbb 1\{P15_j<y\le P50_j\}$, $\mathbb 1\{P50_j<y\le P85_j\}$ | $(0.15,\,0.35,\,0.35)$ |

The Tealbook gives only point forecasts for scenarios. For `q=3` the scenario tails are *constructed*,
assuming the same distances from the median as in the baseline:

$$
P15_j=P50_j-(P50_0-P15_0),\qquad P85_j=P50_j+(P85_0-P50_0). \tag{6.5}
$$

**Closed form for percentile scores** *(own derivation; checked against [P])*. Let the percentile
targets cut the line into regions $R_1,\dots,R_{q+1}$ (the last is the remainder, with no score and
target probability $m_{q+1}=1-\sum_{k\le q}m_k$). Since (6.2) is constant within each region, the
constraints determine it directly:

$$
u_j(y)=\frac{p_j(y)}{p_0(y)}=\frac{m_k}{P_0(R_k)}\quad\text{for }y\in R_k,\qquad
\tau_{j,k}=\log\frac{m_k\,P_0(R_{q+1})}{m_{q+1}\,P_0(R_k)}, \tag{6.6}
$$

$$
\mathrm{ESS}^{ET}_j=\left[\sum_{k=1}^{q+1}\frac{m_k^2}{P_0(R_k)}\right]^{-1}
\qquad\Big(=4F_0(P50_j)\{1-F_0(P50_j)\}\text{ for the median alone}\Big). \tag{6.7}
$$

The tilted density is the baseline rescaled piecewise so that each region carries its target
probability. It is discontinuous at the percentile targets — the origin of the skewness and
multimodality in [P, Fig. 2], which [P] reads as the scenario lying in a region poorly supported by
the baseline. Its c.d.f. and quantile function follow from the baseline's: for $y\in R_k$,
$F_j(y)=\sum_{l<k}m_l+m_k\{F_0(y)-F_0(\text{lower edge of }R_k)\}/P_0(R_k)$. No iteration and no
baseline sample are needed when $F_0$ is known.

*Check.* With the Dec-2007 baseline $\mathrm{ST}(1.3,1.146,0,50)$, (6.7) gives, for the six scenarios in
the order of [P, Table 4], ET-ESS% of 94.3, 28.8, 92.6, 84.2, 99.5, 97.0 (`q=1`; published 94.3, 28.7,
92.6, 84.3, 99.5, 97.1) and 92.4, 20.0, 90.1, 79.3, 99.3, 96.0 (`q=3`; published in Table 6: 92.3,
20.0, 90.1, 79.3, 99.4, 96.0). The differences are Monte Carlo noise in the published figures. See
also the full check of Table 4 in [§10.5](#105-check-of-table-4-by-deterministic-quadrature).

**Scenario identical to the baseline.** [M] skips tilting when every target percentile is within 0.5%
of the baseline's (`max |100·(target_j/target_0 − 1)| ≤ 0.5`) and sets $p_j=p_0$.

### 6.3 Other partial information

Any feature expressible as an expectation fits (6.1): means ($s(y)=y$), more percentiles, and
multivariate scores (indicators in one or more of the univariate dimensions). Extensions mentioned in
[P] without details: point forecasts treated as *modes* (footnote in §6.3: "new theoretical results
(not reported here)"), and percentiles given with uncertainty (§8).

*Caveat (own note).* For an **unbounded** score such as the mean, the tilt (6.2) exists only if
$\int e^{\tau's(y)}p_0(y)\,dy<\infty$. A Student-$t$ or skew-$t$ baseline has no moment generating
function, so a mean constraint alone has **no** entropic-tilting solution, although a solve on a finite
sample returns one (driven by the largest draws). A mean *and a variance* have one there: the scores
$(y,y^2)$ with a negative coefficient on $y^2$ can be integrated against any density. Bounded
scores — indicators — are always admissible.

*When a tilt exists (own note; as built).* Let $D=\{\tau: K(\tau)<\infty\}$ be the set on which the
integral in (6.4a) is finite; it is convex and contains 0. A tilt exists when the minimum of $K$
is attained inside $D$. Three ways in which it is not:

| Case | Example | What happens |
|---|---|---|
| $D=\{0\}$ in the direction needed | a mean on a Student-$t$, skew-$t$ or (upwards) log-normal baseline; $y^4$ raised on a normal baseline | every step away from 0 leaves $D$: refused, with the reason |
| target outside the range of the score | an indicator with target above 1; a mean beyond the support | $K$ decreases without bound: refused |
| target on the edge of that range | an indicator with target exactly 1 | the minimum is approached but not attained (the limit has no density): refused |

*How close to the edge (own choice; as built).* Numerically the last two cases show as a score
that stops varying: its standard deviation under the tilts the search goes through falls towards
0. A target at which it would be below a millionth of its standard deviation under the baseline is
refused as at the edge, or too close to it to compute: for the indicator of an event of baseline
probability 1/2, targets below about $2.5\times10^{-13}$; for $y^2$ on a standard normal, below
$10^{-6}$; for the mean of a gamma with shape 2 and scale 1, below $2\times10^{-6}$, though the tilt
there is a gamma with scale $10^{-6}$. How the search for $\tau$ limits its steps, and when it
refuses, is in [`implementation.md`](implementation.md#43-entropic-tilting-c3), §4.3.

*A search that starts on the border (own note; as built).* The search for $\tau$ starts at 0, which
can itself be on the border of $D$. For $(y,y^2)$ and tails heavier than a normal's, $D$ is
$\{\tau_2<0\}$ with at most a part of the line $\tau_2=0$: all of it that is there is the point 0 for
a Student-$t$, $|\tau_1|<1/b$ for a Laplace baseline of scale $b$. A first Newton step towards
$\tau_2>0$ then has no length that stays in $D$. On a symmetric baseline with mean $\mu_0$ and
variance $\sigma_0^2$ that is the step for every mean $m$ and variance $v$ with
$v+(m-\mu_0)^2>\sigma_0^2$, although most of them have a tilt, with $\tau_2<0$. The search then starts
again from a point inside $D$. What has no tilt:

- on Student-$t$ tails, the baseline's own mean with a larger variance: $K$ falls all the way to 0,
  where $D$ ends. With another mean, any variance has a tilt;
- on exponential tails, a variance above that of the tilt on the mean alone. For a gamma of
  shape $k$ that tilt is a gamma of the same shape, with variance $m^2/k$.

Inside $D$ the search may still have to stay away from its border: for a gamma baseline with scale
$\theta$, $D=(-\infty,1/\theta)$ and the tilt on the mean is the gamma distribution with the same
shape; for a Laplace baseline with scale $b$, $D=(-1/b,1/b)$ and the tilted mean is
$2\tau b^2/(1-\tau^2b^2)$, so every mean can be reached. Membership of $D$ is decided by the tail of
the integrand: $\tau's(y)+\log p_0(y)+\log|y|$ must be decreasing far out on each unbounded side of
the support.

The effective sample size of the tilt is $e^{2K_0(\tau)}/e^{K_0(2\tau)}$, with $K_0$ the function
$K$ for $m=0$: it is zero when $2\tau\notin D$, as for the gamma and Laplace tilts above once the
tilt is strong enough. Such a scenario has a density, but a baseline sample could not be reweighted
into it with finite variance. The integral can also be infinite at a finite end of the support: a
gamma baseline with shape $k$ tilted on $\log y$ is the gamma with another shape $k'$, and
$\int p_j^2/p_0=\Gamma(k)\Gamma(2k'-k)/\Gamma(k')^2$ is infinite for $k'\le k/2$, from the end at
0. There the test is on $2\tau's(y)+\log p_0(y)+\log|y-e|$, which must be decreasing as $y$
approaches the end $e$.

### 6.4 Redundant scenarios

[P, §6.3, footnote]: scenarios whose GDP point forecast is identical to the baseline's or to another
scenario's are excluded; "if included in our synthesis, they would receive equal weight with either
the baseline or one other scenario" (for $\epsilon=0$ only the sum of their weights is identified).

| Tealbook | Excluded | Reason |
|---|---|---|
| Dec 2007 | "More room to grow" | GDP growth 1.9, same as "With better export performance" |
| Dec 2018 | "Supply constraints", "Lower oil prices" | GDP growth 2.4, same as the baseline |

[M] (`cutscen`) implements this as: drop a scenario whose point forecast is within 0.1 of the baseline
median (rounded to one decimal), or within 0.1 of an earlier scenario's. See
[§11](#11-the-paper-and-the-matlab-code-discrepancies-and-quirks), item 8, for a floating-point issue,
and item 13 for a reversed test that, with two groups of close scenarios, drops both members of the
second.

**A diagnostic on the densities** *(own note; as built)*. Equal point forecasts matter because they
give equal densities. The same condition can be stated for any pair of components, however they
were built: components $j$ and $k$ are redundant when the EMR between them,
$\pi_{jk}=\int p_jp_k/(p_j+p_k)$, is 0.5. The package reports the pairs with
$0.5-\pi_{jk}\le\text{atol}$ and leaves the choice of what to drop to the user.

The deficit is $0.5-\pi_{jk}=\tfrac14\int(p_j-p_k)^2/(p_j+p_k)$. How it grows with the distance
between two point forecasts depends on how the densities were built. For a tilt on the median
against its baseline, with $\delta=F_0(P50_j)-\tfrac12$,

$$
0.5-\pi_{0j}=\frac{\delta^2}{2(1-\delta^2)}, \tag{6.8}
$$

which is quadratic: $10^{-6}$ for a median 0.0035 baseline standard deviations away and
$6\times10^{-4}$ for the Dec-2007 "Greater cost pressure" (1.2 against a baseline of 1.3). Two
shifts of the same baseline are quadratic too, as smooth densities are: $10^{-6}$ at about 0.003
standard deviations apart.

Two tilts on the median are not *(own derivation)*. Each is the baseline times one constant below
its median and another above, so with $F=F_0(P50_j)\le G=F_0(P50_k)$ the integral has three pieces,

$$
\pi_{jk}=\frac12\left[\frac{F}{F+G}+\frac{G-F}{1-F+G}+\frac{1-G}{2-F-G}\right], \tag{6.9}
$$

of which (6.8) is the case $F=\tfrac12$. Between the two medians the densities differ by a factor
of order one, since each jumps at its own, and to first order in $G-F$, with $\delta=F-\tfrac12$,

$$
0.5-\pi_{jk}\approx\frac{2\delta^2}{1-4\delta^2}\,(G-F),
$$

linear in the distance unless the two medians are at the baseline's. *Check (own).* On the
Dec-2007 baseline, medians at $-0.35$ and $-0.345$, 0.004 standard deviations apart, give
$7.6\times10^{-4}$ by quadrature and by (6.9); as shifts, $2.3\times10^{-6}$.

The default tolerance, $10^{-6}$, flags densities that are equal for practical purposes. The rule
of [M] is on the forecasts, and no tolerance on the EMR reproduces it. Against the baseline,
$10^{-3}$ is reached a tenth of a standard deviation away (0.13–0.15 on the three Tealbook
baselines), close to the rule. Between two tilts it is reached the sooner, the further they are
from the baseline's median. Of the pairs a tenth apart in [P]'s data, the Dec-2019 "Weaker labor
demand" (1.8) and "Lower long-run equilibrium federal funds rate" (1.9), against a baseline median
of 2.1, give $7.9\times10^{-4}$ and are reported at $10^{-3}$; the Dec-2018 "Greater interest rate
sensitivity" (1.5) and "Foreign slowdown" (1.6), against 2.4, give $5.6\times10^{-3}$ and are not.

*Check.* With the excluded scenarios put back, the pairs reported at the default tolerance are
exactly those of the table above: "With better export performance" and "More room to grow" in
Dec 2007; the baseline, "Supply constraints" and "Lower oil prices", pairwise, in Dec 2018. No pair
is reported among the scenarios [P] keeps, at any of the three dates. At $10^{-3}$ the Dec-2007
baseline and "Greater cost pressure" are reported as well. In the Dec-2018 synthesis with all eight
components, the posterior mode gives the two excluded scenarios the weight of the baseline (0.21
each, against 0.64 for the baseline alone in [P, Table 4]) — "equal weight", as [P] says — and the
maximum-likelihood weights are not unique.

*(Own note.)* "Equal weight" can fail for a copy of the baseline, because the constraint (4.3)
treats the baseline and its copy differently. Moving weight from the baseline to the copy leaves
the mixture unchanged but lowers the cap on every other component. When the constraint holds
another component at the baseline's weight, the baseline keeps more than the copy, and the
maximum-likelihood weights give the copy nothing; in the example below they are unique. With
reference $\mathcal N(3,1)$, baseline $\mathcal N(0,1)$, a copy of it and $\mathcal N(3,1)$
itself, the posterior mode is $(0.498,\,0.003,\,0.498)$ and the maximum-likelihood weights are
$(0.5,\,0,\,0.5)$. With $\mathcal N(1,1)$ as the second scenario, the mode is
$(0.442,\,0.116,\,0.442)$ against reference $\mathcal N(0.5,1)$, where that scenario is tied,
and splits evenly ($0.413$ each) against $\mathcal N(0.2,1)$, where it is not. A pair that does
not include the baseline is treated alike by the constraint, and is split evenly.

---

## 7. Backstop scenario

BPS addresses scenario-set incompleteness by adding one more density to the mixture, a **backstop**
"that can be expected to be supported by future data that is not so well-predicted by the initial
model set" — in BPS applications, an over-dispersed average of the initial densities. In [P, §6.3] it
is "located at the center of the scenarios while being relatively over-dispersed": first the
alternative-scenario densities $p_j$ are built by entropic tilting, then their percentiles define

$$
P50_B=\operatorname*{median}_{j}P50_j,\qquad P15_B=\min_{j}P15_j,\qquad P85_B=\max_{j}P85_j, \tag{7.1}
$$

over the alternative scenarios (not the baseline), and $p_B$ is the entropic tilt of the baseline to
these three percentiles (the `q=3` case of [§6.2](#62-partial-information-entropic-tilting), also when
the scenarios themselves are tilted on the median only). In [M] the $P15_j$, $P50_j$, $P85_j$ are
sample percentiles of each tilted scenario.

The backstop is a "red flag when the scenario set fails to account for risks — especially tail risks —
supported under the statistical reference": Dec 2007, weight 0.27; Dec 2018, weight 0.08. It is
included in all results of [P]. An over-dispersed backstop has general benefits, "but in application
other choices are possible and may be preferred"; the examples suggest backstops with more support in
both tails of the anticipated reference.

*(Own note.)* The backstop is not always more dispersed than every scenario. A tilt on the median
is reproduced exactly by tilting the baseline to its own 15th, 50th and 85th percentiles, and so
is a band at $(0.15, 0.85)$: with a single such scenario, (7.1) gives that scenario again, and
with three the same happens when the middle one is also the widest. The mixture then holds the
same density twice, the modal constraint caps each copy and not their sum, and a weight on the
backstop says nothing about what the scenarios miss. `synthesize` keeps the backstop and warns,
naming the scenario it copies.

---

## 8. Monte Carlo implementation

### 8.1 Algorithm

[P, §5.3 and App. D]. Everything is evaluated on one large **reference random sample** ($n=10^6$ in the
case study).

1. Draw $y^i\sim p$, $i=1,\dots,n$.
2. Baseline importance weights $w_0^i\propto p_0(y^i)/p(y^i)$, normalised to sum to one. The discrete
   distribution $\{y^i,w_0^i\}$ is the Monte Carlo representation of the baseline.
3. Scenario weights $w_j^i$, normalised, for $j>0$:
   - (a) *density completely specified*: $w_j^i\propto p_j(y^i)/p(y^i)$;
   - (b) *partial information*: (i) draw $x^i\sim p_0$ and use it to evaluate the integrals that
     deliver the tilting vector $\tau_j$ ([§6.2](#62-partial-information-entropic-tilting)); (ii)
     tilting weights on the reference draws, $u_j^i\propto\exp\{\tau_j's(y^i)\}$; (iii) compound
     **ET–IS weights** $w_j^i\propto w_0^i\,u_j^i$.
4. Optimise (4.2), with the constraint (4.3) if the baseline is required to be the modal scenario,
   evaluating EMR at each $\alpha$ by direct Monte Carlo integration.

### 8.2 Estimators

With synthesis weights $w_f^i(\alpha)=\sum_{j=0}^{J}\alpha_jw_j^i$ and uniform reference weights
$w_p^i=1/n$:

$$
\hat\pi_{pf}(\alpha)=\frac1n\sum_{i=1}^{n}\frac{w_f^i(\alpha)}{w_f^i(\alpha)+w_p^i}, \tag{8.1}
$$

$$
\mathrm{ESS}\%=\frac{100}{n\sum_{i=1}^{n}(w^i)^2}\quad\text{for any normalised weight vector }w. \tag{8.2}
$$

(8.2) is applied to: the ET weights $u_j$ on a baseline sample ("ET$_j$%"); the weights $w_j$ on the
reference sample ("IS$_j$%"); and $w_f(\alpha)$ (ESS of the synthesis, whose complement is the
incompleteness measure). Per-scenario EMR $\pi_j^*$ is (8.1) at $\alpha=e_j$. Since $n\,w_j^i$ estimates
$p_j(y^i)/p(y^i)$, (8.1)–(8.2) are the sample versions of (3.2) and (3.5).

**Proposal adequacy.** The reference must be a relevant importance-sampling proposal: "in particular,
it should be heavier-tailed than $p_0$". A relatively low baseline ESS calls for a larger $n$. Two
limits of the sample versions *(own notes)*:

- *Heavier-tailed component.* By (3.5), $\mathrm{ESS}=0$ exactly when $\int p_j^2/p=\infty$, i.e. when
  a component's tails are sufficiently heavier than the reference's (for $t$-type tails with degrees
  of freedom $\nu_j$ and $\nu$: when $\nu_j\le\nu/2$). The Monte Carlo estimate (8.2) is then finite
  but meaningless.
- *Finite, but out of reach of the sample.* Short of that limit the integral $\int p_j^2/p$ exists
  but can sit far out in the tails, where a sample of any practical size has no draws; (8.2) then
  overstates the ESS, erratically. For Gaussians with equal means,
  $\mathrm{ESS}=\sigma_j^2\sqrt{2/\sigma_j^2-1/\sigma^2}\,/\sigma$ for $\sigma_j^2<2\sigma^2$ and $0$
  beyond: at $\sigma_j=1.41\,\sigma$ the integrand $p_j^2/p$ is a Gaussian kernel with standard
  deviation $13\,\sigma$. The Dec-2018 baseline against the Tealbook reference is a case in the
  published tables ([§10.5](#105-check-of-table-4-by-deterministic-quadrature)). The EMR has a
  bounded integrand and is not affected.
- *Self-normalisation.* Normalising the weights to sum to one rescales each component to the mass it
  places where the reference has draws. Mass a component puts outside the (effective) support of the
  reference is silently discarded: with $p=U(0,1)$ and $p_j=U(0,2)$ the true EMR is $1/3$, while
  self-normalised weights give $0.5$. [P] assumes common support; an implementation should report the
  captured mass $\frac1n\sum_i p_j(y^i)/p(y^i)$ alongside the results.

**Reported percentiles.** P15/P50/P85 of each scenario and of the synthesis: [M] obtains them by
resampling the relevant sample with replacement under the weights and taking sample percentiles, which
adds noise. They are the quantiles of $p_j$ and of the mixture.

*(Own note.)* For a scenario tilted on its median the resampled median is not centred on the
target. The tilted density jumps at the target, and when the target is in the baseline's tail the
density just above it is thin. About half the time a resample has slightly fewer than half of its
points below the target, and its median is then the first point above — further above the lower the
ET-ESS. For "Financial-based recession" in Dec 2018 (target $-0.7$, ET-ESS 0.6%) the resampled
median at $n=10^6$ ranged from $-0.70$ to $-0.47$ over eight runs; [P, Table 4] prints $-0.6$.

**Where the sampling error comes from** *(own note; numbers in
[§10.5](#105-check-of-table-4-by-deterministic-quadrature))*. Three steps of the algorithm use a
sample, and they can be separated. (i) The importance sampling itself, with exact tilts: at
$n=10^6$ its error is at most one unit of the last printed digit (0.1 points of ESS, less for the
EMR and the weights), except for an ESS whose integral is out of reach of the sample (above). (ii) Estimating the tilts on a baseline sample, and the
backstop's targets from resampled percentiles: this is what moves the backstop's rows. (iii)
Resampling for the reported percentiles.

### 8.3 Implementation note: one representation, two evaluators

*(Own formulation.)* [P, §7] observes that every constructed scenario density has the form
$p_j(y)=c_jw_j(y)p(y)$ with $w_j(y)\propto w_0(y)\exp\{\tau_j's_j(y)\}$ and $w_0(y)\propto p_0(y)/p(y)$,
so that $f(y\mid\alpha)=w(y\mid\alpha)p(y)$ with $w(y\mid\alpha)=\sum_j\alpha_jc_jw_j(y)$, for any
$\alpha$. All quantities above therefore depend on the densities only through the ratios
$r_j(y)=p_j(y)/p(y)$ at a set of nodes. Define an **evaluation design**: nodes $y^i$, base
probabilities $\beta_i$ with $\sum_i\beta_i=1$ approximating $p$, and component masses
$M_{ij}=\beta_ir_j(y^i)$. With $F=M\alpha$:

$$
\pi_{pf}(\alpha)\approx\sum_i\frac{\beta_iF_i}{\beta_i+F_i},\qquad
\nabla\pi_{pf}\approx M'\!\left[\frac{\beta^2}{(\beta+F)^2}\right],\qquad
\nabla^2\pi_{pf}\approx-2\,M'\,\mathrm{diag}\!\left[\frac{\beta^2}{(\beta+F)^3}\right]M, \tag{8.3}
$$

$$
\mathrm{ESS}(\alpha)\approx\frac{\big(\sum_iF_i\big)^2}{\sum_iF_i^2/\beta_i}. \tag{8.4}
$$

Storing masses rather than ratios keeps everything finite where the reference density underflows at a
node; column sums of $M$ are the captured masses $m_j$. *(Own note.)* One factor of the Hessian
in (8.3) is not: where $\beta_i+F_i$ is itself subnormal (a component about 38 standard
deviations out in a normal reference), $2\beta_i^2/(\beta_i+F_i)^3$ is beyond the largest double,
although the terms $2\beta_i^2M_{ij}M_{ik}/(\beta_i+F_i)^3$ are small for the components in the
mixture. Where $\beta_i+F_i$ is below the square root of the smallest normal double
($1.5\times10^{-154}$), the term is formed as $2v_{ij}v_{ik}$ with
$v_{ij}=\beta_iM_{ij}/(\beta_i+F_i)^{3/2}$, whose factors cannot overflow. The denominator of (8.4) is a quadratic form
in the weights, so the ESS of every mixture follows from a $K\times K$ matrix computed once:

$$
\mathrm{ESS}(\alpha)\approx\frac{(m'\alpha)^2}{\alpha'C\alpha},\qquad
C_{jk}=\sum_i\frac{M_{ij}M_{ik}}{\beta_i}\approx\int\frac{p_j(y)\,p_k(y)}{p(y)}\,dy. \tag{8.5}
$$

$C_{jj}=\infty$ is the heavier-tailed case of [§8.2](#82-estimators): the ESS is then zero for every
mixture that gives component $j$ a positive weight. Without common support the two expressions in
(3.5) differ: (8.4)–(8.5) give $1/\int f^2/p$ when the nodes cover the support of $f$ (quadrature:
mass of $f$ where $p$ has none makes the ESS zero) and $(E_p r)^2/E_p r^2$ when the nodes are draws
from $p$ (Monte Carlo: that mass is not seen at all). Two ways to build the design:

- **Monte Carlo** (the paper's method, any dimension): $y^i\sim p$, $\beta_i=1/n$, $M_{ij}=w_j^i$ with
  self-normalised weights, which reproduces (8.1)–(8.2) exactly.
- **Quadrature** (one dimension, deterministic): nodes with quadrature weights $\Delta_i$,
  $\beta_i=\Delta_i\,p(y^i)$, $M_{ij}=\Delta_i\,p_j(y^i)$ exact. No sampling noise, so it serves as a
  reference implementation and for tests. With the closed form (6.6) the whole analysis of [P] becomes
  deterministic ([§10.5](#105-check-of-table-4-by-deterministic-quadrature)). $C$ is accumulated in
  logs, $\Delta_i\exp\{\log p_j+\log p_k-\log p\}$, over a range that extends beyond the nodes kept
  for the EMR: the integrand of $C$ can be far from negligible where all three densities underflow.
  For the same reason no piece beyond a density is much wider than its distance from where that
  density has its mass: the pieces there grow geometrically, as in the tails. For $p=N(0,1)$
  and $p_j=N(0,1.41421^2)$ the integrand of $C_{jj}$ is a Gaussian kernel with standard
  deviation 446, far beyond where either density has mass. The mesh, and what is done where
  $\log p$ itself overflows (beyond about $1.3\times10^{154}$ standard deviations for a normal,
  a Student-$t$ or a skew-$t$), are in
  [`implementation.md`](implementation.md#44-evaluation-design-c5), §4.4.

---

## 9. Multivariate outcomes

[P] presents the method for a vector $y$ — several indicators (real growth, inflation, unemployment)
and/or several future periods — and applies it to a scalar. What the general case requires:

- joint densities $p$, $p_0$ (and $p_j$ where fully specified) that can be evaluated and, for $p$,
  sampled;
- scores as indicator functions "in one or more of the univariate dimensions", so that the target
  $m_j$ is a vector of percentiles of $p_j$ in those dimensions ([M] has this code path, `m > 1`:
  $q$ region indicators per dimension, stacked into one score vector of length $mq$);
- the same Monte Carlo algorithm ([§8.1](#81-algorithm)).

With indicators in more than one dimension the score regions overlap across dimensions, so the closed
form (6.6) no longer applies and (6.3) is solved by Newton. The questions that arise with dimension
are, per [P, §8], not new: "scalability of importance sampling methodology with dimension, and of
[...] entropic tilting with increasing dimension of the [...] score functions". [P] gives no
multivariate application and no construction of joint densities.

[P2] gives both, for two variables and without tilting: joint densities from skew-t marginals and
a Gaussian copula, scenarios as the baseline moved in each variable
([§12.4](#124-several-variables-marginals-and-a-gaussian-copula)). That is what the package
implements for several variables. Tilting a joint density on percentiles of its variables, as
described above, is not implemented.

---

## 10. Case study: inputs and replication targets

Outcome: one-year-ahead real GDP growth. Tealbooks prepared for the December 2007 and December 2018
FOMC meetings, forecasting 2008 and 2019. All numbers below are transcribed from [P] and from [M]
(`AGLW_SelectRBS.m`).

**Verified against the primary sources** *(own check)*: every Tealbook number in
[§10.1](#101-inputs-tealbook-baselines-and-scenarios) and every TVMR percentile in
[§10.2](#102-inputs-reference-percentiles) was compared with the documents [T], for all three dates,
and agrees. Two things the sources make explicit:

- the baseline P15 and P85 are the **"FRB/US stochastic simulations"** 70 percent confidence interval
  for Q4/Q4 real GDP growth, not the "forecast errors" interval printed on the line above it (which is
  wider: e.g. −0.2 to 2.8 against 0.1 to 2.5 for 2008);
- the Dec 2018 TVMR exhibit is on page 80 of that Tealbook; the comment in [M] cites page 84, which
  is the scenario table.

The Outlook-at-Risk percentiles were compared with the series the New York Fed publishes, for all
three dates, and agree ([§10.2](#102-inputs-reference-percentiles)).

### 10.1 Inputs: Tealbook baselines and scenarios

Baseline percentiles (point forecast = P50; bounds of the 70% FRB/US stochastic-simulation interval =
P15, P85):

| Tealbook | Forecast year | P15 | P50 | P85 | Source page |
|---|---|---|---|---|---|
| Dec 2007 | 2008 | 0.10 | 1.30 | 2.50 | I-21 |
| Dec 2018 | 2019 | 1.20 | 2.40 | 3.90 | p. 88 |
| Dec 2019 (Tealbook of 26 Nov 2019; in [M] only) | 2020 | 0.80 | 2.10 | 3.60 | p. 98 |

Scenario point forecasts for GDP growth, treated as medians. For Dec 2007 the value is the average of
2008:H1 and 2008:H2 and [M] **uses it unrounded**; [P, Table 2] prints it to one decimal.

| Dec 2007 (p. I-17) | H1 | H2 | Value in [M] | [P, Table 2] | Used |
|---|---|---|---|---|---|
| Greater housing correction | 0.7 | 1.2 | 0.95 | 1.0 | $\mathcal S_1$ |
| Credit crunch | −1.3 | 0.6 | −0.35 | −0.4 | $\mathcal S_2$ |
| Stronger domestic demand | 1.5 | 1.9 | 1.70 | 1.7 | $\mathcal S_3$ |
| With better export performance | 1.7 | 2.1 | 1.90 | 1.9 | $\mathcal S_4$ |
| More room to grow | 1.5 | 2.3 | 1.90 | — | excluded |
| Greater cost pressure | 1.0 | 1.4 | 1.20 | 1.2 | $\mathcal S_5$ |
| Market-based federal funds rate | 1.1 | 2.0 | 1.55 | 1.6 | $\mathcal S_6$ |

| Dec 2018 (p. 84) | GDP | Used |
|---|---|---|
| Financial-based recession | −0.7 | $\mathcal S_1$ |
| Stronger supply side | 3.1 | $\mathcal S_2$ |
| Supply constraints | 2.4 | excluded |
| Greater interest rate sensitivity | 1.5 | $\mathcal S_3$ |
| Foreign slowdown | 1.6 | $\mathcal S_4$ |
| Lower oil prices | 2.4 | excluded |

| Dec 2019 (p. 90; in [M] only, not in [P]) | GDP |
|---|---|
| Weaker labor demand | 1.8 |
| Positive hysteresis | 2.3 |
| Lower long-run equilibrium federal funds rate | 1.9 |
| Stronger demand | 3.1 |
| Foreign slowdown | 1.4 |
| Easing of trade tensions | 2.5 |

### 10.2 Inputs: reference percentiles

NY Fed Outlook-at-Risk (OaR), one-year-ahead GDP growth ([M] values; [P, Table 1] prints them to one
decimal):

| | P10 | P25 | P50 | P75 | P90 |
|---|---|---|---|---|---|
| Dec 2007 | −1.69 | 0.23 | 1.84 | 3.31 | 4.80 |
| Dec 2018 | −0.03 | 1.14 | 2.12 | 3.03 | 4.01 |
| Dec 2019 (in [M] only) | −0.62 | 0.58 | 1.57 | 2.49 | 3.47 |

**Verified against the source** *(own check, 2 December 2026)*. The interactive page
`newyorkfed.org/research/policy/outlook-at-risk` draws its chart of real GDP growth from the file
`medialibrary/Research/Interactives/Data/outlook-at-risk/oar-growth-time.csv`, one row a month
from January 1989 with columns p10, p25, p50, p75, p90. Its rows for the three dates, to four
decimals:

| Row | p10 | p25 | p50 | p75 | p90 |
|---|---|---|---|---|---|
| 1-Dec-07 | −1.6888 | 0.2312 | 1.8412 | 3.3062 | 4.7970 |
| 1-Dec-18 | −0.0260 | 1.1443 | 2.1208 | 3.0341 | 4.0137 |
| 1-Dec-19 | −0.6210 | 0.5788 | 1.5694 | 2.4871 | 3.4658 |

Every value of [M] is the published one rounded to two decimals. The outcome is the average
growth rate over the next four quarters, which for a December row is growth over the following
calendar year, the Tealbook's Q4-over-Q4 forecast horizon. The rows are dated by month, and
neighbouring months differ by much more than the rounding (the 10th percentile is −0.09 in
November 2019 and −0.62 in December): [M] pairs the Tealbook of 26 November 2019 with the
December row.

Tealbook Time-Varying Macroeconomic Risk (TVMR): percentiles of the one-year-ahead Tealbook forecast
*error*, to which the baseline point forecast is added:

| | P5 | P15 | P50 | P85 | P95 | + baseline P50 |
|---|---|---|---|---|---|---|
| Dec 2018 (p. 80) | −1.7 | −1.1 | 0.1 | 1.2 | 1.9 | 2.4 → (0.7, 1.3, 2.5, 3.6, 4.3) |
| Dec 2019 (p. 86; in [M] only) | −1.5 | −0.9 | 0.2 | 1.4 | 2.1 | 2.1 → (0.6, 1.2, 2.3, 3.5, 4.2) |

TVMR is not available for 2007 (produced since 2017, no past values); OaR has past values from 1989.

### 10.3 Published skew-t parameters ([P, Table 3])

(lc, sc, sk, df) = $(\xi,\omega,\alpha,\nu)$, one decimal as published.

| Tealbook | Density | lc | sc | sk | df |
|---|---|---|---|---|---|
| Dec 2007 | Reference, NY Fed | 2.7 | 2.2 | −0.5 | 3.4 |
| Dec 2007 | Baseline | 1.3 | 1.1 | 0.0 | 50.0 |
| Dec 2018 | Reference, NY Fed | 2.5 | 1.3 | −0.3 | 3.0 |
| Dec 2018 | Reference, Tealbook | 2.1 | 1.1 | 0.5 | 50.0 |
| Dec 2018 | Baseline | 1.2 | 1.9 | 2.1 | 50.0 |

### 10.4 Published results

Columns: P15$_j$, P50$_j$, P85$_j$ (P50 of an alternative scenario is the input; its P15 and P85 are
those of the tilted density; for the baseline all three are inputs); ET$_j$% = ESS of the tilt relative
to the baseline; IS$_j$% = ESS of the ET–IS weights relative to the reference; $\pi_j^*$ = EMR of the
scenario alone; $\hat\alpha_j$ = maximum-likelihood weights; $\alpha_j^*$ = posterior-mode weights. The
constraint $\alpha_0\ge\alpha_j$ applies throughout, and the backstop is included.

**[P, Table 4] — synthesis based on P50 information, NY Fed reference.**

| Dec 2007 | P15 | P50 | P85 | ET% | IS% | $\pi_j^*$ | $\hat\alpha_j$ | $\alpha_j^*$ |
|---|---|---|---|---|---|---|---|---|
| 0 Baseline | 0.1 | 1.3 | 2.5 | 100.0 | 62.6 | 0.41 | 0.31 | 0.27 |
| 1 Greater housing correction | −0.1 | 0.9 | 2.3 | 94.3 | 57.4 | 0.40 | 0.00 | 0.02 |
| 2 Credit crunch | −1.0 | −0.4 | 2.0 | 28.7 | 30.9 | 0.36 | 0.08 | 0.08 |
| 3 Stronger domestic demand | 0.3 | 1.7 | 2.7 | 92.6 | 65.4 | 0.42 | 0.00 | 0.04 |
| 4 Better export performance | 0.4 | 1.9 | 2.9 | 84.3 | 65.2 | 0.42 | 0.31 | 0.27 |
| 5 Greater cost pressure | 0.0 | 1.2 | 2.5 | 99.5 | 61.3 | 0.41 | 0.00 | 0.02 |
| 6 Market-based Fed Funds rate | 0.2 | 1.6 | 2.6 | 97.1 | 64.8 | 0.41 | 0.00 | 0.03 |
| 7 Backstop | −1.0 | 1.4 | 2.9 | 56.4 | 67.2 | 0.43 | 0.31 | 0.27 |
| $f(y\mid\hat\alpha)$ | −0.2 | 1.4 | 2.7 | | 71.5 | 0.43 | | |
| $f(y\mid\alpha^*)$ | −0.2 | 1.4 | 2.7 | | 71.2 | 0.43 | | |

| Dec 2018 | P15 | P50 | P85 | ET% | IS% | $\pi_j^*$ | $\hat\alpha_j$ | $\alpha_j^*$ |
|---|---|---|---|---|---|---|---|---|
| 0 Baseline | 1.2 | 2.4 | 3.9 | 100.0 | 88.5 | 0.47 | 0.74 | 0.64 |
| 1 Financial-based recession | −1.0 | −0.6 | 3.1 | 0.6 | 8.4 | 0.35 | 0.04 | 0.04 |
| 2 Stronger supply side | 1.4 | 3.1 | 4.4 | 84.6 | 67.5 | 0.45 | 0.00 | 0.04 |
| 3 Greater interest rate sensitivity | 0.7 | 1.5 | 3.4 | 69.4 | 70.3 | 0.45 | 0.13 | 0.11 |
| 4 Foreign slowdown | 0.8 | 1.6 | 3.5 | 75.3 | 74.5 | 0.46 | 0.02 | 0.10 |
| 5 Backstop | −1.0 | 1.6 | 4.4 | 2.1 | 37.9 | 0.43 | 0.07 | 0.08 |
| $f(y\mid\hat\alpha)$ | 0.9 | 2.2 | 3.8 | | 91.4 | 0.48 | | |
| $f(y\mid\alpha^*)$ | 0.9 | 2.2 | 3.8 | | 90.9 | 0.48 | | |

**[P, Table 5] — synthesis based on P50 information, Dec 2018, Tealbook reference.**

| Dec 2018 | P15 | P50 | P85 | ET% | IS% | $\pi_j^*$ | $\hat\alpha_j$ | $\alpha_j^*$ |
|---|---|---|---|---|---|---|---|---|
| 0 Baseline | 1.2 | 2.4 | 3.9 | 100.0 | 77.7 | 0.49 | 1.00 | 0.89 |
| 1 Financial-based recession | −1.0 | −0.6 | 3.1 | 0.6 | 0.8 | 0.33 | 0.00 | 0.01 |
| 2 Stronger supply side | 1.4 | 3.1 | 4.4 | 84.7 | 51.0 | 0.47 | 0.00 | 0.05 |
| 3 Greater interest rate sensitivity | 0.7 | 1.5 | 3.4 | 69.6 | 56.3 | 0.44 | 0.00 | 0.02 |
| 4 Foreign slowdown | 0.8 | 1.6 | 3.5 | 75.4 | 61.3 | 0.45 | 0.00 | 0.02 |
| 5 Backstop | −1.0 | 1.6 | 4.4 | 2.1 | 3.2 | 0.40 | 0.00 | 0.01 |
| $f(y\mid\hat\alpha)$ | 1.2 | 2.4 | 3.9 | | 77.7 | 0.49 | | |
| $f(y\mid\alpha^*)$ | 1.2 | 2.4 | 3.9 | | 76.1 | 0.49 | | |

**[P, Table 6] — synthesis based on P15, P50 and P85 information, Dec 2007, NY Fed reference.**

| Dec 2007 | P15 | P50 | P85 | ET% | IS% | $\pi_j^*$ | $\hat\alpha_j$ | $\alpha_j^*$ |
|---|---|---|---|---|---|---|---|---|
| 0 Baseline | 0.1 | 1.3 | 2.5 | 100.0 | 62.6 | 0.41 | 0.30 | 0.26 |
| 1 Greater housing correction | −0.2 | 1.0 | 2.2 | 92.3 | 57.2 | 0.39 | 0.00 | 0.01 |
| 2 Credit crunch | −1.5 | −0.3 | 0.9 | 20.0 | 31.6 | 0.32 | 0.10 | 0.11 |
| 3 Stronger domestic demand | 0.5 | 1.7 | 2.9 | 90.1 | 65.9 | 0.42 | 0.00 | 0.07 |
| 4 Better export performance | 0.7 | 1.9 | 3.1 | 79.3 | 66.1 | 0.42 | 0.30 | 0.26 |
| 5 Greater cost pressure | 0.0 | 1.2 | 2.4 | 99.4 | 61.2 | 0.40 | 0.00 | 0.01 |
| 6 Market-based Fed Funds rate | 0.4 | 1.6 | 2.8 | 96.0 | 65.0 | 0.42 | 0.00 | 0.03 |
| 7 Backstop | −1.5 | 1.4 | 3.1 | 27.7 | 62.4 | 0.43 | 0.30 | 0.26 |
| $f(y\mid\hat\alpha)$ | −0.3 | 1.4 | 2.8 | | 73.0 | 0.44 | | |
| $f(y\mid\alpha^*)$ | −0.3 | 1.4 | 2.8 | | 72.7 | 0.44 | | |

Tied weights (0.31 / 0.27 three times in Table 4; 0.30 / 0.26 in Table 6) are components at the
modal-baseline bound $\alpha_j=\alpha_0$.

Headline readings in [P]: EMR 0.43 and synthesis ESS of 71–72% for Dec 2007 ("the scenario set is
about 28–29% incomplete"), against EMR 0.48 and ESS of about 91% for Dec 2018; with the Tealbook
reference in 2018 the baseline dominates and the scenarios add almost nothing.

Figures to reproduce: Fig. 1 (reference and baseline densities with scenario point forecasts), Fig. 2
(tilted scenario densities against the baseline), Fig. 3 and 4 (density and c.d.f. of the synthesis
against the reference and the baseline, for $\hat\alpha$ and $\alpha^*$), Fig. 5 (EMR, ESS and the
KL-based bound in the Gaussian example).

### 10.5 Check of Table 4 by deterministic quadrature

*(Own check.)* The published tables are Monte Carlo estimates. The package computes the same
quantities without sampling — closed-form tilts (6.6), the backstop (7.1), the quadrature design
of [§8.3](#83-implementation-note-one-representation-two-evaluators), weights from (4.2)–(4.3)
with $\epsilon=0$ and $\epsilon=0.005/K$ — and this section compares the two: first with the
published one-decimal parameters, then with densities fitted to the raw percentiles, then
against the authors' sampling procedure, repeated.

**From the published one-decimal parameters.** With the reference $\mathrm{ST}(2.7,2.2,-0.5,3.4)$,
the baseline $\mathrm{ST}(1.3,1.146,0,50)$ and the unrounded scenario medians of
[§10.1](#101-inputs-tealbook-baselines-and-scenarios), the Dec-2007 panel of Table 4 is already
reproduced: the maximum-likelihood weights exactly, the posterior-mode weights within 0.01, the
percentiles and ET-ESS within the last digit, EMR within 0.01. IS-ESS is about one point lower
throughout, the effect of the rounded reference parameters. Table 6 is reproduced as closely;
where a printed percentile differs by 0.1 the unrounded median (0.95, −0.35 or 1.55) sits on a
rounding boundary. The backstop targets $(P15,P50,P85)$ are $(-1.04,\,1.375,\,2.85)$ for Table 4,
$(-1.55,\,1.375,\,3.10)$ for Table 6 and $(-1.06,\,1.55,\,4.42)$ for Dec 2018.

The structure of the weights is as published. In Dec 2007 "Better export performance" and the
backstop are held at the baseline's weight in both columns and four scenarios have
$\hat\alpha_j=0$ exactly; in Dec 2018 no constraint binds and only "Stronger supply side" is at
zero; with the Tealbook reference the baseline takes everything. In Dec 2007 the modal-baseline
constraint costs concordance: the backstop on its own has EMR 0.429, above the 0.428 of the
constrained synthesis. For Dec 2018 the percentiles and ET-ESS need the fitted baseline: the
one-decimal parameters give baseline percentiles $(1.24, 2.46, 3.98)$ instead of
$(1.2, 2.4, 3.9)$.

The baseline rows involve no tilting:

| Baseline against | IS% computed | IS% published | $\pi_0^*$ computed | $\pi_0^*$ published |
|---|---|---|---|---|
| Dec 2007, NY Fed reference (Table 4) | 61.5 | 62.6 | 0.405 | 0.41 |
| Dec 2018, NY Fed reference (Table 4) | 88.5 | 88.5 | 0.475 | 0.47 |
| Dec 2018, Tealbook reference (Table 5) | **40.4** | **77.7** | 0.486 | 0.49 |

The first two rows agree. In the third the EMR agrees and the ESS does not. There the reference
$\mathrm{ST}(2.1,1.1,0.5,50)$ has a lighter right tail than the baseline $\mathrm{ST}(1.2,1.9,2.1,50)$:
of $\int p_0^2/p$, 49% lies beyond the reference's $1-10^{-4}$ quantile and 36% beyond its
$1-10^{-6}$ quantile. A reference sample of $n=10^6$ has about one draw in the region that carries
a third of the integral, so (8.2) overstates the ESS. The fitted densities below settle how much
of the distance to 77.7 is rounding of the parameters and how much is the estimator. The IS%
column of Table 5 is not a replication target for the deterministic evaluator; its EMR and
weight columns are.

**From the raw percentiles, with fitted densities** *(own check; the package's replication tests)*.
The densities are now fitted to the percentiles of [§10.1](#101-inputs-tealbook-baselines-and-scenarios)–
[§10.2](#102-inputs-reference-percentiles) as in [§5.2](#52-quantile-matching-fit), instead of
entered with their published one-decimal parameters.

*Table 3.* Fitted $(\xi,\omega,\alpha,\nu)$, published values in parentheses:

| Density | Fitted | Published |
|---|---|---|
| Dec 2007, reference (NY Fed) | (2.683, 2.166, −0.515, 3.393) | (2.7, 2.2, −0.5, 3.4) |
| Dec 2007, baseline | (1.300, 1.146, 0.000, 50) | (1.3, 1.1, 0.0, 50) |
| Dec 2018, reference (NY Fed) | (2.458, 1.269, −0.327, 3.037) | (2.5, 1.3, −0.3, 3.0) |
| Dec 2018, reference (Tealbook) | (2.088, 1.146, 0.460, 50) | (2.1, 1.1, 0.5, 50) |
| Dec 2018, baseline | (1.153, 1.879, 2.128, 50) | (1.2, 1.9, 2.1, 50) |

Every parameter is within 0.05 of the printed value. The fitted densities reproduce the reference
percentiles with a root-mean-square error of 0.001 (0.027 for the one-decimal Tealbook percentiles)
and the baseline percentiles exactly; the printed parameters give 0.04–0.08.

*Tables 4 and 6.* With these densities every column agrees with the published tables to about the
last printed digit, for both dates. Counted by the distance between the published number and the
unrounded value, in units of the last printed digit (`agreement` in `scripts/replicate_paper.jl`),
the Dec-2007 panel of Table 4 has 67 of its 74 numbers to the printed digit, 6 within one unit and
1 further away; the Dec-2018 panel 47, 8 and 3 of 58; Table 6 66, 6 and 2 of 74. Outside the
backstops the percentiles are within 0.051 (bar the median of −0.6 below), ET-ESS within 0.14,
IS-ESS within 0.12 (the one-point shortfall seen above was the rounding of the reference
parameters), EMR within 0.006 and both sets of weights within 0.005. The synthesis ESS is 71.5 and
71.2 for Dec 2007 and 91.4 and 90.9 for Dec 2018, as published (72.9 and 72.7 in Table 6, published
73.0 and 72.7). The six numbers further than one unit are:

- the backstops: IS-ESS 67.07 against 67.2 in the Dec-2007 panel; ET-ESS 27.3 against 27.7 and
  IS-ESS 62.1 against 62.4 in Table 6; IS-ESS 39.8 against 37.9 in the Dec-2018 panel, where the
  backstop's targets depend on the percentiles of the "Financial-based recession" tilt, which [M]
  obtains by resampling at an effective sample size of 0.6% (the same noise that prints its median
  as −0.6 instead of −0.7, one unit away);
- in the Dec-2018 panel, the ET-ESS of "Greater interest rate sensitivity", 69.54 against 69.4
  (Table 5 prints 69.6 for the same tilt), and the IS-ESS of "Financial-based recession", 8.52
  against 8.4.

*Table 5.* Percentiles, ET-ESS, EMR and weights agree as well: $\hat\alpha=(1.00,0,0,0,0,0)$ and
$\alpha^*=(.89,.01,.05,.02,.02,.01)$ to two decimals, EMR $.49,.33,.47,.44,.45,.40$. The IS-ESS
column does not, and the comparison now isolates the estimator:

| Table 5, IS% | Quadrature | Monte Carlo (8.2), $n=10^6$, eight unseeded replications (M5) | Published |
|---|---|---|---|
| 0 Baseline | 67.8 | 73.7 – 79.7 | 77.7 |
| 1 Financial-based recession | 0.8 | 0.8 | 0.8 |
| 2 Stronger supply side | 40.5 | 41.1 – 54.2 | 51.0 |
| 3 Greater interest rate sensitivity | 54.0 | 35.1 – 56.4 | 56.3 |
| 4 Foreign slowdown | 58.3 | 53.8 – 61.5 | 61.3 |
| 5 Backstop | 3.3 | 3.2 – 3.5 | 3.2 |

The paper's estimator applied to the fitted densities reproduces the published figures, and the
exact values are lower: by ten points for the baseline, and for the synthesis, whose ESS is 67.8%
and 66.3% rather than 77.7% and 76.1%. The reading of Table 5 in [P] — the baseline dominates and
the scenarios add almost nothing — is unaffected, since it rests on the EMR and the weights; the
"incompleteness" of that scenario set relative to the Tealbook reference is a third rather than a
quarter. The cause is as described above: of $\int p_0^2/p$, 34% lies beyond the reference's 99th
percentile, 22% beyond $1-10^{-4}$ and 13% beyond $1-10^{-6}$. This ESS is also very sensitive to the
reference scale — 49% at $\omega=1.10$, 68% at the fitted $1.146$, 82% at $1.20$ — which is why the
one-decimal parameters gave 40–50%.

**The authors' procedure, repeated** *(own check; `scripts/replicate_paper.jl`)*. The algorithm of
[§8.1](#81-algorithm) as coded in [M] — tilts estimated on a baseline sample, ET–IS weights on the
reference sample, backstop targets and all percentiles by resampling — was run eight times at
$n=10^6$ on the fitted densities, with the package's optimiser in place of `fmincon`.

Every published entry of Tables 4, 5 and 6 lies within three standard deviations of the eight
runs, allowing half a unit of the last printed digit. That includes the twelve entries more than
one unit of the last printed digit from the exact value, and the median of −0.6, one unit away:

| Entry | Published | Exact | Authors' procedure: average (range) |
|---|---|---|---|
| Table 4, Dec 2007: backstop IS% | 67.2 | 67.07 | 67.09 (67.01 – 67.37) |
| Table 4, Dec 2018: backstop IS% | 37.9 | 39.8 | 39.8 (38.0 – 42.2) |
| Table 4, Dec 2018: "Greater interest rate sensitivity" ET% | 69.4 | 69.54 | 69.60 (69.51 – 69.72) |
| Table 4, Dec 2018: "Financial-based recession" IS% | 8.4 | 8.52 | 8.49 (8.17 – 8.70) |
| Table 4, Dec 2018: "Financial-based recession" P50 | −0.6 | −0.70 | −0.63 (−0.70 – −0.47) |
| Table 6: backstop ET% | 27.7 | 27.3 | 27.4 (27.1 – 27.7) |
| Table 6: backstop IS% | 62.4 | 62.1 | 62.3 (61.6 – 62.6) |
| Table 5: baseline IS% | 77.7 | 67.8 | 73.9 (60.2 – 78.7) |
| Table 5: "Stronger supply side" IS% | 51.0 | 40.5 | 47.0 (33.7 – 52.2) |
| Table 5: "Greater interest rate sensitivity" IS% | 56.3 | 54.0 | 55.4 (51.8 – 56.6) |
| Table 5: "Foreign slowdown" IS% | 61.3 | 58.3 | 60.2 (55.6 – 61.6) |
| Table 5: synthesis IS%, $\hat\alpha$ and $\alpha^*$ | 77.7, 76.1 | 67.8, 66.3 | 73.9, 72.3 (60.3 – 78.7, 58.7 – 77.2) |

- **Backstops.** Sampling error in the backstop's targets, which [M] takes from resampled
  percentiles: the exact value is the centre of the runs, and the published one a draw from
  them.
- **The median of −0.6** for a scenario defined by a median of −0.7 is the resampling effect of
  [§8.2](#82-estimators).
- **The ET-ESS of "Greater interest rate sensitivity"** is sampling error in the tilt, which [M]
  estimates on a baseline sample: Table 5, on another sample, prints 69.6 for the same tilt.
- **Table 5.** The runs are centred above the exact effective sample size, by six points for
  the baseline, and spread over up to eighteen. This is the importance sampling itself, not the
  tilting: the package's Monte Carlo evaluator, with exact tilts, gives 75.4 for the baseline on
  one sample.
- **Everything else is stable.** Across the runs the EMR moves by at most 0.006 and the weights
  by at most 0.005, with the same components tied to the baseline and the same ones at exactly
  zero in every run, as in the exact solution.

**The authors' optimiser** *(own check, a local computation with MATLAB R2026b)*. [M] computes
the weights with `fmincon` at MATLAB's default options
([§11](#11-the-paper-and-the-matlab-code-discrepancies-and-quirks), item 1): the interior-point
algorithm, derivatives by forward finite differences, a first-order optimality tolerance of
$10^{-6}$. To measure what that changes, `fmincon` was called as [M] calls it — from equal
weights, on the simplex, with (4.3) as linear inequalities, minimising $-\pi_{pf}$ for
$\hat\alpha$ and $-\log\pi_{pf}-\epsilon\sum_j\log\alpha_j$ for $\alpha^*$ — on the exact design
of each panel, the masses of [§8.3](#83-implementation-note-one-representation-two-evaluators).
All eight runs stop with exit flag 1 (first-order optimality within the tolerance), each at a
value of $\lambda$ below that of the package's weights, by $3\times10^{-11}$ to $3\times10^{-6}$:

- the weights differ by at most $1.4\times10^{-4}$, except the maximum-likelihood weights of the
  Dec-2018 panel of Table 4, where `fmincon` puts $1.5\times10^{-3}$ more on "Foreign slowdown",
  most of it taken from "Greater interest rate sensitivity", for $4\times10^{-7}$ less in
  $\pi_{pf}$;
- the EMR differs by at most $1.3\times10^{-6}$, the IS-ESS of the synthesis by less than 0.002
  points, its percentiles by at most $1.3\times10^{-4}$;
- of the 96 printed numbers of Tables 4–6 that depend on the weights (both columns of weights,
  and the percentiles, IS% and EMR of both synthesis rows), either set of weights gives 92 to the
  printed digit, 2 within one unit and 2 further away, the IS% of the synthesis rows of Table 5;
- one printed digit changes, at a rounding boundary: the IS% of the posterior-mode synthesis of
  Table 5 is 66.2502 with the package's weights and 66.2496 with `fmincon`'s, 66.3 or 66.2, ten
  points from the published 76.1 either way.

The optimiser accounts for none of the distances to the published tables.

### 10.6 Limits to exact replication

| Item | Cause | Consequence |
|---|---|---|
| Last digit of the published tables | Monte Carlo noise ($n=10^6$, no seed), resampled percentiles | tolerances of the order of the last published digit |
| Fitted skew-$t$ parameters to several decimals | optimiser at default tolerances; the Tealbook reference is weakly identified in $\nu$ | compare fitted quantiles and downstream tables; parameters only to the printed decimal |
| Weights to more than two decimals | `fmincon` run at default tolerances with numerical derivatives, up to $1.5\times10^{-3}$ from the optimum ([§10.5](#105-check-of-table-4-by-deterministic-quadrature)); flat objective | compare to two decimals and assert the structure (ties, zeros). In the event the published two decimals are reproduced exactly or within 0.006 |
| IS% in Table 5 (Tealbook reference) | reference lighter-tailed than the baseline on the right: the Monte Carlo ESS (8.2) is biased upwards, by ten points for the baseline ([§10.5](#105-check-of-table-4-by-deterministic-quadrature)) | compare EMR and weights; IS% is reproduced only on draws, within a spread of eighteen points across runs |
| IS% of the Dec-2018 backstop; ET% of the Table 6 backstop | backstop targets are resampled percentiles in [M], of a tilt with ET-ESS 0.6% in Dec 2018 | compare within 2 points and 0.5 points; the published values are within the range of the authors' procedure |
| P50 of a scenario with a low ET-ESS | resampled median lands above the target about half the time ([§8.2](#82-estimators)) | the exact median is the input; published $-0.6$ for an input of $-0.7$ |
| Dec 2019 data | present in [M], absent from [P] | no published target |

---

## 11. The paper and the MATLAB code: discrepancies and quirks

**Within the paper.**

| # | Item | Position taken |
|---|---|---|
| a | The note under Table 4 describes the last two columns as weights "with and without the backstop"; the column headers ($\hat\alpha_j$, $\alpha_j^*$), the figure captions and [M] (`alphaH`, `alphaS`) show they are the maximum-likelihood and posterior-mode weights, both with the backstop. The note is left over from an earlier draft. | columns are $\hat\alpha$ and $\alpha^*$ |
| b | Indexing: §2.2 has alternatives $j=1{:}J-1$ and the backstop $j=J$; §3.1 and §6.3 write $j=1{:}J$ for the alternatives. | §1 convention; the backstop is built from the alternatives only |
| c | Table 2 prints "Greater housing correction" as 1.0 and Table 4 as 0.9; "Credit crunch" is −0.4 in Table 4 and −0.3 in Table 6. All are roundings of the unrounded 0.95 and −0.35. | use unrounded values |
| d | Table 1 prints the reference percentiles to one decimal; [M] uses two decimals. | use [M]'s values |
| e | The Dec 2018 "Financial-based recession" row prints P50 = −0.6 for a scenario tilted to median −0.7. | resampling noise at ET-ESS 0.6% (item 7 below) |

**In the MATLAB code** — features the implementation does not copy.

| # | In [M] | Note |
|---|---|---|
| 1 | Optimiser options (`optimoptions`, tolerances $10^{-15}$) are defined but not passed to `fmincon` | results are at MATLAB's default tolerances: weights within $1.5\times10^{-3}$ of the optimum, which changes no comparison with the tables ([§10.5](#105-check-of-table-4-by-deterministic-quadrature)) |
| 2 | The baseline's shape is meant to be fixed at 0 when the interval is symmetric, but the test `TBd==TBu` compares a negative with a positive distance and never fires | harmless: a symmetric input yields shape ≈ 0 anyway |
| 3 | The shipped `qsn.m` is a *split-normal* quantile with a different signature; `psn`, `sn_cumulants` are missing | in the skew-normal branch ($\nu=\infty$) of the skew-$t$ functions `pskt` and `skt_cumulants` stop on the missing functions, and `qskt` silently returns split-normal quantiles; not used, since $\nu\le 50$ |
| 4 | Sampling by c.d.f. inversion of $10^6$ uniforms (`parfor`) | (5.2) is exact and fast |
| 5 | $\tau_j$ is estimated on an independent sample from the baseline, then applied to the reference sample | two sources of Monte Carlo noise; (6.6) removes both |
| 6 | Newton for $\tau_j$ runs 20 iterations without a convergence test | a convergence criterion and safeguards are needed for general scores |
| 7 | Scenario, backstop and synthesis percentiles come from resampled draws | noisy when the ESS is low |
| 8 | Redundancy test `abs(Δ) < 0.1` on one-decimal data is decided by floating point: $\vert 1.3-1.2\vert$ and $\vert 1.6-1.5\vert$ evaluate to $0.10000000000000009$ (both kept), but $\vert 1.9-1.8\vert$ evaluates to $0.09999999999999987$, so in the Dec 2019 set "Lower long-run equilibrium federal funds rate" (1.9) would be dropped against "Weaker labor demand" (1.8) | redundancy is reported as a diagnostic with an explicit tolerance; exclusions are listed explicitly, never applied silently |
| 9 | "Scenario equals baseline" is tested as a *relative* difference of percentile values against sample percentiles of the baseline | ill-behaved when a percentile is near zero (Dec 2007 P15 = 0.1); a probability-scale test is better |
| 10 | Baseline fit: residuals wrapped in `abs()`, three residuals for four variables, $\nu$ pinned by equal bounds with a start (30) outside them | the fit is exactly identified once $\nu$ is fixed; formulate it that way |
| 11 | Dirichlet penalty uses $\epsilon=0.005/J$ with `J` = total number of components | equals (4.4) |
| 12 | No random seed is set anywhere | published digits are not reproducible bit-for-bit |
| 13 | The redundancy loop (`AGLW_main.m`) skips excluded scenarios with `if ismember(exc,jj)`, arguments reversed: true only while every excluded index equals `jj`. Once two are excluded, excluded scenarios are visited again and exclude their neighbours, earlier ones included | $[1, 1.05, 2, 2.05]$ with baseline 3.0 keeps only 1, and $[1, 1.03, 1.06]$ keeps nothing, where the rule of [§6.4](#64-redundant-scenarios) keeps $[1, 2]$ and $[1]$ *(own check)*; the paper's three sets are not affected |

---

## 12. The second paper: scenarios by location shift and several variables

[P2] applies the synthesis of [P] to the December 2007 Greenbook against two references of the
time and to the December 2018 Tealbook, for growth alone and for growth and core inflation
jointly. The objects and the criterion are those of [§2](#2-setting)–[§4](#4-synthesis-weights):
the mixture (2.1), the expected misclassification rate (3.1), the posterior-mode weights (4.2)–(4.3)
with the modal-baseline constraint. What differs is how the densities are built, and that there
are two variables.

| | [P] | [P2] |
|---|---|---|
| Scenario from a point forecast | entropic tilt of the baseline to that median ([§6.2](#62-partial-information-entropic-tilting)) | the baseline moved to that median ([§12.2](#122-scenario-densities-by-location-shift)) |
| Baseline fit | location, scale and shape free, $\nu=50$ | location at the forecast, shape 0, $\nu=50$; scale free ([§12.1](#121-the-baseline)) |
| Backstop | in every published table | in none; described in [P2, §8.4] with a reference to [P] |
| Reported | percentiles, ET%, IS%, EMR, $\hat\alpha$, $\alpha^*$ | ESS%, EMR, $\alpha^*$; residual divergence in the text |
| Outcome | scalar | scalar, and a pair ([§12.4](#124-several-variables-marginals-and-a-gaussian-copula)) |
| $\epsilon$ | $0.005/K$ | $0.05$ in the text, $0.005/K$ in the computations ([§14](#14-the-second-paper-and-its-code-discrepancies-and-quirks)) |

Everything in this section is implemented; [§12.7](#127-auxiliary-constructions-outside-the-package)
lists what [P2] does before the synthesis that the package takes as given.

### 12.1 The baseline

The baseline is the staff forecast $m_0$ with the bounds $(q_{15},q_{85})$ of its 70 percent
confidence interval. [P2] fits a skew-t with the location at $m_0$, no skewness and 50 degrees of
freedom, leaving the scale alone free ([M2]: `ML_FitSkewT(QQb,qqB,yp,50,0,[],qqB(2))`). The
distribution is then symmetric, its median is $m_0$ exactly, and the least-squares scale has the
closed form *(own derivation)*

$$
\omega_0=\frac{q_{85}-q_{15}}{2\,T_{50}^{-1}(0.85)} , \tag{12.1}
$$

$T_\nu$ being the Student-t distribution function: the fitted interval is the published one
re-centred on the forecast. A published interval that is not symmetric is therefore not matched.
For December 2018 growth it is $(1.2, 3.9)$ around $2.4$; the fit gives $(1.05, 3.75)$.

In the package: `fit_skewt(target; fixed = (location = m0, shape = 0, dof = 50))`.

### 12.2 Scenario densities by location shift

A scenario known by its point forecast $m_j$ is given the density of the baseline, moved: in
[P2, §7.1] the location of the baseline goes to the point forecast, and scale, skewness and
degrees of freedom stay as they are.

$$
p_j(y)=p_0\big(y-(m_j-m_0)\big) . \tag{12.2}
$$

For a skew-t baseline $(\xi_0,\omega_0,\alpha_0,\nu_0)$ this is the skew-t
$(\xi_0+m_j-m_0,\ \omega_0,\ \alpha_0,\ \nu_0)$ ([M2] adds the difference between the two
forecasts to the location of the baseline: `Sprm(ss,1)=Bprm(:,1)+theta`). $m_0$ is the median of the baseline, so that the median of $p_j$ is $m_j$ whatever the
shape of the baseline; with the symmetric baseline of [§12.1](#121-the-baseline) it is also its
location.

Shift and tilt use the same information and give different scenarios *(own note)*:

- a shift moves every percentile by $m_j-m_0$; a tilt to the median leaves the density
  proportional to the baseline on each side of $m_j$, so its tails stay where the baseline's are.
  For the Credit crunch of December 2007 ($m_j=-0.35$, baseline $1.3$, scale $1.146$) the 85th
  percentile is $0.85$ under the shift and about $2.0$ under the tilt;
- the shifted density is smooth; the tilted one has a jump at $m_j$;
- the distance from the baseline, measured by the effective sample size
  $1/\int p_j^2/p_0$, is the tilting ESS $1/\sum_k m_k^2/P_0(R_k)$ of (6.7) for a tilt and has no
  such form for a shift; for a normal baseline it is $\exp\{-(m_j-m_0)^2/\omega_0^2\}$. The
  tilt is by construction the density with that median closest to the baseline in
  Kullback–Leibler divergence, and the shift is further away: for the Credit crunch the
  effective sample size is 16.5 percent against 28.8, and the misclassification rate between
  the two versions of the scenario is 0.42;
- two scenarios with the same point forecast are the same density under either construction, and
  one with the forecast of the baseline is the baseline.

[P2, §8.2] treats both constructions as a second best, since either places the path of the
scenario inside the uncertainty of the baseline; the first best is a full predictive distribution
for each scenario.

In the package: `location_shift(baseline, m)`, and `Scenario(name; median = m, method = :shift)`.
The shift is defined for any baseline, not only a skew-t. Any other baseline comes back wrapped
by Distributions (`AffineDistribution`); quadrature and the plots look through the wrapper to the
parts of a mixture and the jumps of a tilt.

### 12.3 Residual divergence

[P2, eqn. in §6.1] reports how far the synthesis is from the reference as

$$
\tilde\pi_{pf}=0.5-\pi_{pf}(\alpha^*) , \tag{12.3}
$$

zero if and only if the mixture reproduces the reference. [P2] stresses that the diagnostic is
one-sided: a large value shows that the scenario set does not span the reference, a small one
shows numerical fit and not necessarily economic coverage. It is reported next to
$100-\mathrm{ESS}$, the incompleteness measure of [P] ([§3.4](#34-effective-sample-size)).
[P2, §7.1] describes the two as monotonically related and notes that the EMR flattens at high
concordance. They are different functionals of the density ratio, so the relation is not exact
*(own note)*; in the published tables they rank the components alike, and the flattening is
visible: against the Tealbook reference of December 2018 the synthesis and the baseline have
the same EMR to two decimals and effective sample sizes three and a half points apart
([§13.4](#134-published-results)). In the package: `residual_divergence`.

### 12.4 Several variables: marginals and a Gaussian copula

For $y=(y_1,\dots,y_d)'$ [P2, appendix A.2] builds each joint density from $d$ univariate
skew-t marginals $f_k$, with distribution functions $F_k$, and a Gaussian copula with correlation
matrix $\rho$:

$$
p(y)=c\big(F_1(y_1),\dots,F_d(y_d)\big)\prod_{k=1}^{d}f_k(y_k),\qquad
c(u)=|\rho|^{-1/2}\exp\Big\{-\tfrac12\,z'(\rho^{-1}-I)\,z\Big\},\quad z_k=\Phi^{-1}(u_k) . \tag{12.4}
$$

A draw is $y_k=F_k^{-1}(\Phi(z_k))$ with $z\sim N(0,\rho)$. Each variable has exactly its
marginal, which is why [P2] prefers this to the multivariate skew-t of Azzalini and Capitanio
(2003), whose marginals are not skew-t distributions with parameters one can set. The dependence
is that of a normal vector, with no tail dependence beyond what $\rho$ implies; [P2, §8.3]
presents it as a workaround, the reference ideally being a joint assessment in the first place.

- **Reference, baseline and scenarios share $\rho$.** Only the marginals differ.
- **A scenario** is a point forecast for each variable; each marginal of the baseline is moved
  as in (12.2) and the copula is unchanged.
- **$\rho$ is not the correlation of $y$** *(own note)*. It is the correlation of the normal
  scores $z$; the Pearson correlation of $y$ is smaller in absolute value when the marginals are
  skewed or heavy-tailed. [P2] nevertheless sets $\rho$ to the Pearson correlation of model
  draws ([§12.7](#127-auxiliary-constructions-outside-the-package)); with $\rho=0.005$ in the
  application the difference does not matter.
- **Numerical form** *(own note)*. $z_k=\Phi^{-1}(F_k(y_k))$ is computed from the logarithm of
  the nearer tail probability, $\Phi^{-1}$ applied to $\log F_k$ or to $\log(1-F_k)$, so that it
  stays accurate where $F_k$ rounds to 0 or 1. [M2] instead clamps $z$ to $\pm 8$.

  This works only if the logarithms are themselves accurate there, and a log tail computed as
  the logarithm of a rounded probability is not: it is $-\infty$ about eight standard deviations
  out for a mixture with a normal part, and the density would then be taken as zero. The
  marginals that the package builds therefore have log tails in a form that cannot round:
  - a tilt on percentiles: the baseline's log tail plus the logarithm of the constant of its
    outer interval;
  - a tilt on scores, beyond its outer knots: $\log p(y)+\log\int p/p(y)$, whatever the size of
    the probability;
  - a mixture: $\log\sum_i w_i\exp(\log F_i)$;
  - an affine transformation: the log tail of its base, at $(y-\mu)/\sigma$;
  - a truncated distribution: the difference of two log tails of the untruncated one, on the side
    of the point where they are small;
  - a Student-$t$: that of the skew-$t$ without skew, since the library's is lost far out ($-\infty$
    at $10^9$ for one degree of freedom, where it is $-21.9$).

  A score that is still infinite where the density is not stops the grid with an error, with
  two exceptions *(own construction)*. At an end of the support or beyond it the tail
  probability is 0 exactly, and the node has density 0. Within $10^{-8}$ interquartile ranges
  inside a finite end, where the tail of a moved or truncated marginal rounds to $-\infty$, it
  is taken as the density times the distance to the end.
- **Ignoring dependence.** [P2, appendix A.2] mentions the alternative
  $w_j^i\propto\prod_k\big(p_{j,k}(y^i)/p_k(y^i)\big)^{\gamma_k}$ with $\gamma_k\ge 0$. With
  $\gamma_k=1$ this is (12.4) with $\rho=I$, available as a correlation of zero. Other values of
  $\gamma_k$ are not density ratios and are not implemented.

The synthesis itself is unchanged: (2.1), (3.1), (4.1) with $y$ a vector. In the package:
`GaussianCopulaDistribution(marginals, correlation)`, moved by `location_shift`, and `synthesize`
with joint distributions.

The backstop for several variables is not defined in [P2]. The package builds it variable by
variable, as in [§7](#7-backstop-scenario) for each marginal, and gives it the copula of the
baseline *(own construction)*; [M2] has a different one, never used in a published table
([§14](#14-the-second-paper-and-its-code-discrepancies-and-quirks), item 9).

### 12.5 Evaluation on draws

[P2, appendix A] evaluates everything on $n=10^6$ draws $y^i$ from the reference, as [P] does
([§8](#8-monte-carlo-implementation)), with one simplification: the scenario densities are known
in closed form, so the importance weights $w_j^i\propto p_j(y^i)/p(y^i)$ are computed directly
and nothing is estimated on a sample of the baseline. The estimators are (8.1) and (8.2). The
Monte Carlo evaluator of the package does this for joint distributions in any number of
variables.

### 12.6 Evaluation on a grid for two variables

*(Own construction; not in [P2].)* A density of the form (12.4) is, at the point
$(y_1^a,y_2^b)$ of a grid that is the product of two sets of points, a function of quantities
known on each set: $\log f_k$ and the normal score $z_k$. The marginal distribution functions,
which are the expensive part, are therefore evaluated once for each point of each axis and not
once for each node, and a deterministic design in the sense of
[§8.3](#83-implementation-note-one-representation-two-evaluators) costs about as much as two
designs of one variable.

- **Axes.** Each axis is cut into the pieces on which the quadrature of one variable, run on the
  marginals of that variable, ends: refined until the masses, the misclassification rates and
  the integrals $\int p_{j,k}^2/p_k$ of the marginals have converged, and extended into the
  tails as far as those integrals need. The nodes are the pairs of Gauss–Legendre points of the
  pieces, at most 8 a piece.
- **Cross moments.** $C_{jk}=\int p_jp_k/p$ is summed in logs over all nodes. The nodes of a
  cell (below) are then kept only if it holds more than $10^{-5}$ times the tolerance of the
  mass of a density or of a misclassification rate. The rate counts: when two densities are far
  apart it lives along the band where they cross, in cells cut several times, and no node there
  holds a measurable share of any mass.
- **Divergence.** $1+\chi^2(p_j\,\|\,p)=\int p_j^2/p$ cannot decrease when a variable is added
  (data-processing inequality for the $\chi^2$ divergence). If the integral for one marginal is
  infinite, the joint one is, and $C_{jj}$ is set to infinity: an effective sample size of
  exactly 0, as in one variable. The joint integral can be infinite also when both marginal ones
  are finite *(own derivation)*. Towards the ends of the supports $\log p=-\tfrac12z'\rho^{-1}z$ in
  the normal scores of (12.4), but for terms that cancel in $p_j^2/p$ or are of a lower order, and
  $z_k^2$ grows like $-2\log$ of the tail probability of variable $k$: like $2\nu_k\log|y_k|$ for a
  tail of index $\nu_k$. With $S=\operatorname{diag}(\sqrt{\nu_1},\sqrt{\nu_2})$ for each density, the
  integral over tails that are powers in both variables is finite when

  $$
  2\,S_j\rho_j^{-1}S_j-S_p\rho_p^{-1}S_p \quad\text{is positive definite}, \tag{12.4a}
  $$

  which for a common correlation $\rho$ and $2\nu_{jk}>\nu_{pk}$ in both variables is
  $|\rho|\,\big|2\sqrt{\nu_{j1}\nu_{j2}}-\sqrt{\nu_{p1}\nu_{p2}}\big|
  <\sqrt{(2\nu_{j1}-\nu_{p1})(2\nu_{j2}-\nu_{p2})}$. A component with marginals $t_{50}$ and
  $t_{50}$ against a reference with $t_{90}$ and $t_5$ has an effective sample size of 0 from
  $\rho=0.392$ on, and of 0.96 just below. Where two densities have the same marginals, (12.4a) is
  the condition for two normal distributions, $2\rho_j^{-1}-\rho_p^{-1}$ positive definite, whatever
  those marginals are. For other tails the entries of $S$ are replaced by the limits of the
  ratios of the log tail probabilities, side by side and corner by corner of the plane; the
  same rule holds next to a finite end that the supports share, with $\log$ of the distance to it.
  For the table of [§13.4](#134-published-results) the left side of the inequality is at most a
  hundredth of the right one. The masses and the misclassification rates are not concerned.
- **Cells.** The pieces are chosen for the marginals, and the joint densities can change much
  faster than those. Two normal distributions with correlation $\rho$ and a shift $\delta$
  between them differ along a band about $1/|\Sigma^{-1}\delta|$ wide: 0.040 for
  $\rho=0.99$, standard deviations 1 and 2 and $\delta=(0.3,-0.3)$ (0.024 with unit standard
  deviations), many times narrower than the pieces. Each cell of the grid, a piece of each
  axis, is therefore compared with its four
  quarters on the same integrals as a piece in one variable (masses, misclassification rates,
  $\int p_j^2/p$, the misclassification rate of the equal-weight mixture) and cut in four
  until the two agree within the tolerance relative to the total of each integral, eight times
  at most. A cell that holds less than a thousandth of the tolerance of every integral is not
  compared.
- **What is not controlled.** The axes reach as far as the integrals of the marginals need.
  An integral of two variables can need more: a component with correlation 0.99 against
  independent variables has $\int p_j^2/p$ running out along the diagonal, far beyond where
  either marginal integral has died out. The design is flagged as not converged, not extended,
  when a density does not integrate to one on the grid within $\max(10^{-6}, 10\,\text{rtol})$,
  when the outermost pieces hold more than that share of a mass, a misclassification rate or a
  finite $\int p_j^2/p$, when a cell still disagrees with its quarters after eight cuts, or when the
  cells whose nodes are dropped hold more than the tolerance of a mass or a misclassification
  rate.

*(Own check.)* For two normal distributions with common covariance and Mahalanobis distance
$\Delta$ the effective sample size is $e^{-\Delta^2}$ and the misclassification rate that of
$N(0,1)$ against $N(\Delta,1)$. At $\rho=0.5$ the grid gives both to $10^{-14}$. At $\rho=0.99$
the cells are what makes it right: without them the misclassification rate of a shifted
component was 1.7% to 4% too high in designs reported as converged; with them both quantities
are within $10^{-8}$ of the exact ones, relative, up to $\rho=0.999$. At $\rho=0.9999$ each
density lies along a ridge 0.014 wide in the normal scores, which eight cuts do not always
resolve, and the design is then flagged. For the table of [§13.4](#134-published-results) 6,244
of the 7,800 cells are compared and none is cut: the grid has 446,000 nodes and takes a third
of a second.

*(Own check.)* A design reported as converged is not always within the tolerance at strong
correlation. A cell agrees with its quarters within the tolerance relative to totals of the
first pass, before any cell is cut; on cells much wider than the ridge that pass overstates a
small misclassification rate, and the errors of thousands of cells, each within its own
tolerance, add up. On shifts of normal distributions with standard deviations 1 and 2, at the
default tolerance of $10^{-10}$, the misclassification rates of converged designs are within
$6\times10^{-9}$ of the exact ones up to $\rho=0.995$; across the ridge they are up to
$3.5\times10^{-8}$ off at $\rho=0.999$ and $3.8\times10^{-7}$ at $0.9999$. A smaller tolerance
brings the error down with it: the last is $5\times10^{-9}$ off with $10^{-12}$.

### 12.7 Auxiliary constructions outside the package

[P2] prepares its inputs with three constructions that need data the package does not have.
Their results are taken as inputs ([§13](#13-case-study-of-the-second-paper-inputs-and-replication-targets)).
The model behind the three, a large Bayesian vector autoregression, is specified in a document
of its own, `docs/method/bvar.md`, and implemented (`fit_bvar`, `bvar_draws`, `bvar_forecast`).
On the authors' data it gives the correlation of the first construction to 0.014 and the
quantiles of the second to 0.04; how far that is from their run is in that document, §12.1.

**Copula correlation** ([P2, appendix A.3]). $\rho$ is the sample Pearson correlation matrix of
draws from the predictive distribution of a large Bayesian vector autoregression at the horizon
of the forecast (four quarters). The model supplies the dependence only; the marginals are the
fitted skew-t distributions. For December 2018 the correlation between GDP growth and core PCE
inflation is
$0.005$ ([M2], `LargeBVAR/results/201812_h4.mat`).

**From CPI to core PCE inflation** ([P2, appendix B]). The Outlook-at-Risk gives percentiles
$q_\tau$ of CPI inflation; the Tealbook forecasts core PCE inflation. For each pair of
probabilities $(\tau,1-\tau)$, with $v^{c}$ and $v^{x}$ the quantiles of CPI and of core PCE
inflation in the forecasts of the vector autoregression,

$$
\theta_1=(q_{1-\tau}-q_\tau)\,\frac{v^{x}_{1-\tau}-v^{x}_\tau}{v^{c}_{1-\tau}-v^{c}_\tau},\qquad
\theta_2=\frac{q_{1-\tau}+q_\tau-2q_{0.5}}{q_{1-\tau}-q_\tau},
$$

$$
\tilde q_\tau=q_{0.5}+\tfrac12\,\theta_1(\theta_2-1),\qquad \tilde q_{1-\tau}=\tilde q_\tau+\theta_1 . \tag{12.5}
$$

The range of each pair is scaled by the ratio of the ranges in the model and its asymmetry
around the median is kept. The percentiles are then moved by the difference between the
projections of the two inflation rates. This one is implemented, because it is arithmetic on
published numbers once the model quantiles are given:
`ScenarioSynthesis.RisksAndUncertainty.core_pce_percentiles`.

**The references of December 2007** ([P2, appendices C and D]). The Blackbook of the Federal
Reserve Bank of New York published its forecast distribution as a chart; the authors read the
histogram off it by optical character recognition. Blackbook and Survey of Professional
Forecasters both give probabilities for annual-average growth, which the authors convert into
quantiles of growth over the four quarters with conditional forecasts of the vector
autoregression, and then fit a skew-t. The fitted parameters are in [M2] and are used as they
are. The histograms are in the package (`dec2007.annual_average`) and so is the conversion
(`bvar_forecast` with a `condition`; `docs/method/bvar.md`, §10), but not the data it needs;
run on the authors' data it gives references of the same shape, 0.12 and 0.06 lower (that
document, §12.2).

---

## 13. Case study of the second paper: inputs and replication targets

The Tealbook inputs are those of [§10.1](#101-inputs-tealbook-baselines-and-scenarios); what
follows is what [P2] adds or uses differently. In the package:
`ScenarioSynthesis.RisksAndUncertainty.dec2007` and `.dec2018`.

### 13.1 December 2007

Outcome: real GDP growth in 2008, Q4 over Q4. Baseline $0.1/1.3/2.5$ (P15/P50/P85). Scenarios
and point forecasts as in [§10.1](#101-inputs-tealbook-baselines-and-scenarios), unrounded
($0.95$, $-0.35$, $1.70$, $1.90$, $1.90$, $1.20$, $1.55$). Two scenarios have the forecast
$1.90$: [P2] keeps *More room to grow* and leaves out *With better export performance*; [P] does
the opposite. Under either construction the two are the same density, so the choice changes a
name and nothing else.

References ([P2, Table "Skew-t parameters"]; exact values from [M2], `BB200712_h4.mat`):

| | $\xi$ | $\omega$ | $\alpha$ | $\nu$ | printed in [P2] |
|---|---|---|---|---|---|
| Blackbook | 4.214888 | 3.591812 | −2.311982 | 14.432079 | 4.2, 3.6, −2.3, 14.3 |
| Survey of Professional Forecasters | 3.010497 | 1.525679 | −0.574266 | 8.803072 | 3.0, 1.5, −0.6, 8.8 |
| Baseline, by (12.1) | 1.3 | 1.145809 | 0 | 50 | 1.3, 1.1, 0.0, 50.0 |

The Blackbook gives negative growth a probability of 25.9 percent and the survey 7.0 percent
*(own check; [P2] says 25 and 7)*.

### 13.2 December 2018, growth

Outcome: real GDP growth in 2019, Q4 over Q4. Baseline $1.2/2.4/3.9$. Scenarios: Financial-based
recession $-0.7$, Stronger supply side $3.1$, Greater interest rate sensitivity $1.5$, Foreign
slowdown $1.6$; Supply constraints and Lower oil prices have the forecast of the baseline, $2.4$,
and are left out.

References, fitted from the percentiles of [§10.2](#102-inputs-reference-percentiles):

| | fitted *(own)* | printed in [P2] |
|---|---|---|
| Outlook-at-Risk | 2.4576, 1.2687, −0.3267, 3.0372 | 2.5, 1.3, −0.3, 3.0 |
| Tealbook's own assessment, $\nu$ fixed at 30.8 | 2.1466, 1.1162, 0.3870, 30.8 | 2.2, 1.1, 0.4, 30.8 |
| Tealbook's own assessment, $\nu$ free | 2.0879, 1.1460, 0.4605, 50 | — |
| Baseline, by (12.1) | 2.4, 1.2890, 0, 50 | 2.4, 1.3, 0.0, 50.0 |

The degrees of freedom of the Tealbook reference are not identified by five one-decimal
percentiles. The package takes 30.8, the value printed in [P2]. The authors' shipped code does
not give it
([§14](#14-the-second-paper-and-its-code-discrepancies-and-quirks), item 4) *(own check, MATLAB
R2026b)*:

- its search runs to the bound, 50; the objective falls all the way there, with nothing flat at
  30.8;
- the script then refits with $\nu$ fixed at 30, which gives $(2.1504,\ 1.1143,\ 0.3824,\ 30)$,
  the same as the fit of the package at 30. Its location rounds to the printed 2.2; that of the fit
  at 30.8, 2.1466, does not.

With 30.8 the effective sample sizes of the published table are matched to half a point; with
50 they are not (90.6 for the baseline and 84.6 for the synthesis, against 91.8 and 88.6). With
30 three more numbers of the panel are to the printed digit (the effective sample sizes 62.9,
33.3 and 39.9): 13, 2 and 2 by the rule of [§13.5](#135-how-close-the-replication-is), against 10, 2 and 5.

### 13.3 December 2018, growth and core PCE inflation

Second variable: core PCE inflation in 2019, Q4 over Q4. Baseline $1.2/2.0/2.8$, hence
$\omega_0=0.763873$ by (12.1).

| Scenario | GDP growth | Core PCE inflation |
|---|---|---|
| Baseline | 2.4 | 2.0 |
| Financial-based recession | −0.7 | 1.9 |
| Stronger supply side | 3.1 | 2.0 |
| Supply constraints | 2.4 | 2.6 |
| Greater interest rate sensitivity | 1.5 | 2.0 |
| Foreign slowdown | 1.6 | 1.7 |
| Lower oil prices (left out) | 2.4 | 1.9 |

Reference for growth: the Outlook-at-Risk fit of [§13.2](#132-december-2018-growth). Reference
for inflation: the Outlook-at-Risk percentiles of CPI inflation, converted by (12.5).

| Probability | 0.10 | 0.25 | 0.50 | 0.75 | 0.90 |
|---|---|---|---|---|---|
| Outlook-at-Risk, CPI inflation | 0.24 | 0.93 | 1.72 | 2.55 | 3.34 |
| Vector autoregression, CPI | 0.550181 | 1.363341 | 2.237971 | 3.121888 | 3.892910 |
| Vector autoregression, core PCE | 0.965742 | 1.385998 | 1.844500 | 2.299413 | 2.708349 |
| Converted: core PCE inflation | 0.9485 | 1.3097 | 1.7200 | 2.1511 | 2.5645 |

The projections of the two inflation rates are both 2.0, so the last step of the conversion
moves nothing. The skew-t fitted to the converted percentiles with $\nu$ fixed at 30 is
$(1.3081,\ 0.7475,\ 1.0069,\ 30)$ *(own)*. Thirty is the value at which the authors' search
starts, and the package keeps it. It is not where a
search of theirs stopped *(own check, MATLAB R2026b)*:

- their joint script, `AGLW_Multiivariate_v1.m`, fits each marginal with $\nu$ free; a block that
  would fix a common $\nu$ is commented out;
- on the converted percentiles its search stops at $\nu=31.24$, where the objective is flat. The
  minimum is near 37.3, where the free fit of the package lands;
- the parameters printed in [P2]'s figure, with $\nu=30$, are those of other percentiles
  ([§14](#14-the-second-paper-and-its-code-discrepancies-and-quirks), item 2).

The table does not decide between 30 and 31.24: by the rule of
[§13.5](#135-how-close-the-replication-is) the panel has 13, 4 and 3 numbers with 30, and 15, 2
and 3 with 31.24, and the entries that differ move by 0.08 to 0.16 points, about as much as
they spread on draws. Free, the fit of the package gives $\nu=37.3$, the same EMR and weights to
three decimals, and effective sample sizes up to 1.7 points lower: 10, 4 and 6. Correlation of
the copula: $\rho=0.004986686$; with $\rho=0$ the weights change by less than 0.001.

### 13.4 Published results

ESS is the effective sample size relative to the reference, in percent; $\alpha^*$ the
posterior-mode weight. The right-hand columns are the package's, by quadrature *(own check)*;
the last is the effective sample size relative to the baseline, which [P2] does not report.

**December 2007, Blackbook reference** ([P2, Table "Scenario Synthesis", §7.1])

| | ESS | EMR | $\alpha^*$ | ESS | EMR | $\alpha^*$ | from baseline |
|---|---|---|---|---|---|---|---|
| Baseline | 57.9 | 0.396 | 0.238 | 57.9 | 0.396 | 0.238 | 100.0 |
| Greater housing correction | 54.0 | 0.383 | 0.009 | 54.0 | 0.383 | 0.009 | 91.5 |
| Credit crunch | 37.1 | 0.313 | 0.238 | 37.1 | 0.313 | 0.238 | 16.5 |
| Stronger domestic demand | 61.5 | 0.407 | 0.238 | 61.5 | 0.407 | 0.238 | 89.0 |
| More room to grow | 62.7 | 0.410 | 0.238 | 62.8 | 0.410 | 0.238 | 77.1 |
| Greater cost pressure | 56.9 | 0.393 | 0.011 | 56.9 | 0.393 | 0.011 | 99.3 |
| Market-based federal funds rate | 60.3 | 0.404 | 0.027 | 60.3 | 0.404 | 0.027 | 95.5 |
| Synthesis | 69.3 | 0.430 | | 69.3 | 0.430 | | |

**December 2007, Survey of Professional Forecasters reference**

| | ESS | EMR | $\alpha^*$ | ESS | EMR | $\alpha^*$ | from baseline |
|---|---|---|---|---|---|---|---|
| Baseline | 61.1 | 0.419 | 0.313 | 61.0 | 0.419 | 0.313 | 100.0 |
| Greater housing correction | 47.4 | 0.379 | 0.007 | 47.4 | 0.379 | 0.007 | 91.5 |
| Credit crunch | 14.3 | 0.221 | 0.013 | 14.3 | 0.221 | 0.013 | 16.5 |
| Stronger domestic demand | 76.7 | 0.456 | 0.313 | 76.6 | 0.456 | 0.313 | 89.0 |
| More room to grow | 83.2 | 0.469 | 0.313 | 83.2 | 0.469 | 0.313 | 77.1 |
| Greater cost pressure | 57.1 | 0.408 | 0.009 | 57.0 | 0.408 | 0.009 | 99.3 |
| Market-based federal funds rate | 71.0 | 0.443 | 0.031 | 71.0 | 0.443 | 0.031 | 95.5 |
| Synthesis | 74.5 | 0.452 | | 74.5 | 0.452 | | |

Residual divergence 0.070 (Blackbook) and 0.048 (survey); $100-\mathrm{ESS}$ 30.7 and 25.5
percent ([P2, §7.1]; the package gives 0.0702, 0.0483, 30.7, 25.5).

**December 2018, growth, Outlook-at-Risk reference** ([P2, §7.2])

| | ESS | EMR | $\alpha^*$ | ESS | EMR | $\alpha^*$ | from baseline |
|---|---|---|---|---|---|---|---|
| Baseline | 90.6 | 0.481 | 0.476 | 90.6 | 0.481 | 0.475 | 100.0 |
| Financial-based recession | 15.5 | 0.229 | 0.069 | 15.5 | 0.229 | 0.069 | 1.2 |
| Stronger supply side | 62.7 | 0.434 | 0.153 | 62.7 | 0.434 | 0.153 | 75.7 |
| Greater interest rate sensitivity | 79.2 | 0.465 | 0.133 | 79.2 | 0.465 | 0.133 | 63.4 |
| Foreign slowdown | 83.0 | 0.471 | 0.169 | 83.0 | 0.471 | 0.170 | 69.6 |
| Synthesis | 96.0 | 0.492 | | 96.0 | 0.492 | | |

**December 2018, growth, Tealbook reference**

| | ESS | EMR | $\alpha^*$ | ESS | EMR | $\alpha^*$ | from baseline |
|---|---|---|---|---|---|---|---|
| Baseline | 91.8 | 0.493 | 0.871 | 91.8 | 0.493 | 0.871 | 100.0 |
| Financial-based recession | 0.2 | 0.137 | 0.003 | 0.1 | 0.136 | 0.003 | 1.2 |
| Stronger supply side | 62.9 | 0.464 | 0.086 | 62.8 | 0.464 | 0.087 | 75.7 |
| Greater interest rate sensitivity | 33.3 | 0.426 | 0.018 | 33.1 | 0.426 | 0.018 | 63.4 |
| Foreign slowdown | 39.9 | 0.438 | 0.022 | 39.7 | 0.438 | 0.022 | 69.6 |
| Synthesis | 88.6 | 0.491 | | 88.2 | 0.491 | | |

Against this reference the baseline alone is closer than the synthesis (EMR 0.493 against 0.491,
ESS 91.8 against 88.2): the maximum-likelihood weights put everything on the baseline, and the
prior moves 13 percent of the weight to scenarios that do not help.

**December 2018, growth and core PCE inflation, Outlook-at-Risk reference** ([P2, §7.3])

| | ESS | EMR | $\alpha^*$ | ESS | EMR | $\alpha^*$ | from baseline |
|---|---|---|---|---|---|---|---|
| Baseline | 69.5 | 0.459 | 0.376 | 69.6 | 0.459 | 0.376 | 100.0 |
| Financial-based recession | 13.1 | 0.225 | 0.060 | 13.1 | 0.224 | 0.060 | 1.2 |
| Stronger supply side | 48.2 | 0.415 | 0.152 | 48.3 | 0.415 | 0.153 | 75.7 |
| Supply constraints | 17.3 | 0.347 | 0.006 | 17.3 | 0.347 | 0.006 | 56.3 |
| Greater interest rate sensitivity | 60.8 | 0.444 | 0.030 | 60.7 | 0.444 | 0.030 | 63.4 |
| Foreign slowdown | 70.1 | 0.462 | 0.376 | 70.2 | 0.462 | 0.376 | 60.2 |
| Synthesis | 79.9 | 0.477 | | 80.0 | 0.477 | | |

### 13.5 How close the replication is

*(Own check.)* [P2] has three result tables with five panels, one for each reference; they print
100 numbers. The quadrature of the package gives 80 of them to the printed digit, 12 within one
unit of the last digit, and 8 further away. The distance is that between the published number
and the exact value before rounding, in units of the last printed digit: half a unit or less,
one unit or less, more. The same rule counts the tables of [P] (226, 26 and 12 of 264 numbers).
The eight are in two panels:

| Panel | Entry | Published | Exact |
|---|---|---|---|
| 2018 growth, Tealbook | Financial-based recession, EMR | 0.137 | 0.1359 |
| | Stronger supply side, ESS% | 62.9 | 62.79 |
| | Greater interest rate sensitivity, ESS% | 33.3 | 33.10 |
| | Foreign slowdown, ESS% | 39.9 | 39.66 |
| | Synthesis, ESS% | 88.6 | 88.20 |
| 2018 growth and inflation | Baseline, ESS% | 69.5 | 69.62 |
| | Foreign slowdown, ESS% | 70.1 | 70.21 |
| | Synthesis, ESS% | 79.9 | 80.02 |

The published numbers are estimates on $10^6$ draws without a recorded seed.
`scripts/replicate_risks.jl` repeats that computation: four runs of $10^6$ draws from the
reference with different seeds, the weights optimised exactly on each sample. Every one of the
100 published numbers is within three standard deviations of the average of the runs, rounding
allowed for. Against the Blackbook, the survey and the Outlook-at-Risk the runs fix every number
to a tenth of a point; the effective sample sizes spread over 1.0 point in the Tealbook panel
and 1.3 in the joint one.

- **Joint panel.** The published effective sample sizes of Foreign slowdown and of the synthesis
  lie inside the ranges of the runs, and the baseline's 69.5 just below its runs (69.58 to
  69.65).
- **Tealbook panel.** The five published values are each at or just above the highest of the
  four runs, so sampling error accounts for them only loosely. The other candidate is the
  degrees of freedom of that reference: with 30, the value the authors' code uses, three of the
  five are to the printed digit (33.3, 39.9 and 62.9; [§13.2](#132-december-2018-growth)).

**The authors' optimiser** *(own check, a local computation with MATLAB R2026b)*. [M2] calls
`fmincon` as [M] does ([§14](#14-the-second-paper-and-its-code-discrepancies-and-quirks),
item 4). The check of [§10.5](#105-check-of-table-4-by-deterministic-quadrature), repeated on
the five panels, gives the same answer. Every run stops with exit flag 1, below the value of
$\lambda$ at the package's weights. The posterior-mode weights differ by at most
$1.2\times10^{-4}$ (the maximum-likelihood weights, which only the figures use, by
$1.1\times10^{-3}$), the ESS of the synthesis by at most 0.0013 points and its EMR by
$8\times10^{-7}$. Of the 40 printed numbers that depend on the weights, the weights and the
synthesis rows, either set of weights gives 34 to the printed digit, 4 within one unit and 2
further away, and no printed digit changes. The four within one unit are weights,
$5.5\times10^{-4}$ to $8.2\times10^{-4}$ from the exact value, in panels where `fmincon` moves no
weight by more than $1.1\times10^{-4}$; the two further away are the ESS of the synthesis in the
Tealbook and joint panels, in the table above.

What this agreement needs, none of it stated in [P2]: $\epsilon=0.005/K$; the references of
December 2007 at the precision of [M2], not the printed one decimal; the *converted* percentiles
for the inflation reference, with $\nu=30$ for its fit; and $\nu=30.8$, as [P2] prints it, for
the Tealbook reference. With the degrees of freedom that the authors' shipped code gives instead
(30 for the Tealbook reference, 31.24 for inflation;
[§13.3](#133-december-2018-growth-and-core-pce-inflation)) the count would be 85, 10 and 5.

---

## 14. The second paper and its code: discrepancies and quirks

[M2] is the replication package of [P2] (`AGLW_Univariate2007.m`, `AGLW_Univariate_v1.m`,
`AGLW_Multiivariate_v1.m`, `AGLW_LargeBVAR.m`, `functions/`). It is distributed under
CC BY-ND 4.0: it is read for input numbers and compared with as a black box, and no part of it is
adapted here.

| # | Where | What | Position taken |
|---|---|---|---|
| 1 | [P2, §6.1] | The text sets $\epsilon=0.05$ and attributes the value to [P]. [P] uses $0.005/K$, and so does [M2] (`epsilon = 0.005/J`, $J$ the number of components). With $0.05$ no weight can be below $\epsilon/(1+K\epsilon)=0.037$ ([§4.5](#45-a-lower-bound-on-the-weights)); the table has $0.009$. *(Own check: with $0.05$ the Blackbook weights are between 0.12 and 0.16.)* | Default $0.005/K$. |
| 2 | [P2, figure of the bivariate references] | The inset gives the inflation reference as $(0.9, 1.4, 1.0, 30.0)$. These are the parameters of the fit to the CPI percentiles *before* the conversion (12.5), with $\nu$ refitted at 30 by the rule of the univariate scripts (item 4): free, it runs to 49.5 *(own check, MATLAB R2026b)*. The published table is reproduced with the converted percentiles, $(1.31, 0.75, 1.01, 30)$, and not with those: the reference is then twice as wide, EMR of the baseline 0.437, weight of Supply constraints 0.14. The same inset gives the location of the growth reference as 2.6; the table of the analysis of growth alone prints 2.5, and the fit is 2.46. | Converted percentiles; for growth, the fit of [§13.2](#132-december-2018-growth). |
| 3 | [P2, Table of skew-t parameters, 2007] | Blackbook degrees of freedom printed as 14.3; 14.43 in [M2]. | [M2]. |
| 4 | [M2], `ML_FitSkewT` and the scripts | The fit starts $\nu$ at 30 with the bound 50. The two univariate scripts (`AGLW_Univariate_v1.m`, `AGLW_Univariate2007.m`) refit a reference whose fitted $\nu$ exceeds 49 with $\nu$ fixed at 30; the joint script does not. For the Tealbook reference of 2018 the search runs to the bound and the refit gives $\nu=30$; [P2] prints 30.8, which no run of the shipped code gives *(own check, MATLAB R2026b)*. For inflation the joint script fits $\nu$ freely and stops at 31.24, where the objective is flat. For the weights, `fmincon` options are defined and not passed, as in [M]; [§13.5](#135-how-close-the-replication-is) measures the effect. | $\nu$ given as input for those two references: 30.8 as printed, and 30 (`fixed = (dof = 30.8,)`, `fixed = (dof = 30,)`; [§13.2](#132-december-2018-growth), [§13.3](#133-december-2018-growth-and-core-pce-inflation)). |
| 5 | [P2, appendix B] and [M2] | The paper centres the converted percentiles with Blue Chip forecasts; [M2] uses the Tealbook projections of the two inflation rates (both 2.0 in December 2018, so the step moves nothing). | The shift is an argument. |
| 6 | [P2, §7.1] and [P] | Of the two December 2007 scenarios with forecast 1.9, [P2] keeps *More room to grow*, [P] *With better export performance*. | Each data module follows its paper. |
| 7 | [P2, footnote in §7.1] and [P] | [P2] notes that the Outlook-at-Risk did not exist in real time in 2007, and uses the Blackbook and the survey; [P] uses the Outlook-at-Risk for that date. | None needed. |
| 8 | [M2], `AGLW_CutScen`, and `AGLW_Multiivariate_v1.m` | A scenario is flagged in a variable when its forecast, rounded to two decimals, is within 0.05 of the baseline's or of an earlier scenario's; in one variable that flag drops it. In several variables it is dropped when it is flagged in every variable *and* its distances from the baseline, summed over the variables and rounded to one decimal, are at most 0.1 (`kj=find(sum([exc excJ],2)==nV+1)`). *Lower oil prices* $(2.4, 1.9)$ is flagged in growth by the baseline (2.4), in inflation only because *Financial-based recession* also forecasts 1.9 (the baseline has 2.0), and on the sum, at 0.1. With that scenario's inflation at 1.8 it would be kept, its distance from the baseline unchanged; so are $(2.4, 2.1)$ and $(2.5, 2.0)$, also 0.1 away. | No automatic rule; `redundant` reports pairs by EMR ([§6.4](#64-redundant-scenarios)). That pair has EMR 0.4979: not flagged at the default tolerance, flagged at $5\times10^{-3}$. |
| 9 | [M2], backstop | With `Backstop = true` (never, in the published tables) the backstop is a skew-t *fitted* to the three percentiles (min P15, median P50, max P85), symmetric with $\nu=50$, not a tilt of the baseline as in [P]. | Tilt, as in [§7](#7-backstop-scenario); variable by variable for several. |
| 10 | [M2], copula density | Normal scores clamped to $\pm 8$; distribution function by `pskt`. That function (twice `mvtcdf`) has an absolute error of about $10^{-16}$ and is not monotone in the far tails of the marginals with $\nu=50$ (0 at $-45$, $-30$ and $-15$, $5.6\times10^{-17}$ at $-60$, where the truth is $10^{-17}$ to $10^{-55}$): beyond $\vert z\vert=8$ the clamp hides it, and it matters only for $7.5\lesssim\vert z\vert<8$, about $5\times10^{-5}$ in log density. The sampler's `qskt(normcdf(z))` saturates (105104.63 for 110282.74 at $z=8$, Inf at 8.5). On $2\times10^4$ joint draws the weights differ only where $\vert z\vert>8$, with a share below $10^{-13}$, and ESS and EMR agree to six digits *(own check)*. | Scores from log tail probabilities ([§12.4](#124-several-variables-marginals-and-a-gaussian-copula)). |
| 11 | [M2] | No random seed; an option for a t copula for the reference, estimated from the model draws and not used in the published results (file names carry `_n_`, the normal copula). | Gaussian copula only. |
| 12 | [M2], effective sample size | `100/(nd*sum(w.^2))` with normalised weights: the estimator (8.2), whose bias is discussed in [§10.5](#105-check-of-table-4-by-deterministic-quadrature). | Exact integrals by quadrature; the sample estimator on draws. |
| 13 | [P2, Figures 4, 6 and 9] and [M2] | The figures draw the synthesis with the maximum-likelihood weights $\hat\alpha$ (`alphaS` in the three scripts), while the tables and the text report the posterior mode $\alpha^*$. The published curves equal the maximum-likelihood mixture of the package to $4\times10^{-5}$ *(own check)*. Against the Tealbook reference of 2018 those weights are all on the baseline, so the synthesis drawn in Figure 6 is the baseline; the posterior-mode mixture peaks at 0.301 instead of 0.308. | `scripts/risks_figures.jl` draws the maximum-likelihood mixture, as the figures do. |
| 14 | [P2, Figures 8 and 9] and [M2], `ML_contourf3`, `ML_contourf4` | The regions of highest density hold their probability of the mass *inside the plotting box*: the cumulative mass on a $201\times201$ grid is normalised by its total over the box, the floor and ceiling of the pooled 1st and 99th percentiles, $((-3, 7), (0, 4))$ for December 2018, which holds 0.970 of the reference. The published 5, 25, 50, 75 and 95% regions hold 4.9, 24.3, 48.5, 72.8 and 92.2% of the distribution; that rule reproduces their extents to 0.01–0.03 *(own check)*. | Regions of the stated probability of the whole distribution, as the captions say: the outer region of the reference spans growth from $-3.44$ to $7.00$, the paper's from $-2.52$ to $6.26$. |

---

## 15. References

- Adrian, T., Boyarchenko, N. and Giannone, D. (2019). Vulnerable growth. *American Economic Review* 109(4).
- Adrian, T., Giannone, D., Luciani, M. and West, M. (2025). Scenario Synthesis and Macroeconomic Risk.
  arXiv:2505.05193; Finance and Economics Discussion Series 2025-036, Board of Governors of the Federal
  Reserve System, doi:10.17016/FEDS.2025.036. — **[P]**
- Adrian, T., Giannone, D., Luciani, M. and West, M. (2026). Predictive Concordance for Parameter
  Optimisation and Mixture Synthesis. arXiv:2606.14382. — **[P3]**
- Adrian, T., Giannone, D., Luciani, M. and West, M. (2026). Risks and Uncertainty in Monetary Policy.
  arXiv:2606.16708; Finance and Economics Discussion Series 2026-061, Board of Governors of the Federal
  Reserve System. — **[P2]**
- Azzalini, A. and Capitanio, A. (2003). Distributions generated by perturbation of symmetry with
  emphasis on a multivariate skew *t* distribution. *JRSS B* 65, 367–389.
- Brignone, D., Goel, S., Lloyd, S., Mantoan, G., Raviraj, N. and Renzetti, A. (2026).
  [Making scenarios add up: spanning risks with scenario synthesis](https://www.bankofengland.co.uk/bank-insights/2026/making-scenarios-add-up-spanning-risks-with-scenario-synthesis).
  Bank of England, 16 July 2026.
- Chernis, T., Koop, G., Tallman, E. and West, M. (2024). Decision synthesis in monetary policy.
  Bank of Canada Staff Working Paper 2024-30; arXiv:2406.03321.
- Johnson, M. C. and West, M. (2025). Bayesian predictive synthesis with outcome-dependent pools.
  *Statistical Science* 40(1), 109–127.
- McAlinn, K. and West, M. (2019). Dynamic Bayesian predictive synthesis in time series forecasting.
  *Journal of Econometrics* 210(1), 155–169.
- Robertson, J. C., Tallman, E. W. and Whiteman, C. H. (2005). Forecasting using relative entropy.
  *Journal of Money, Credit, and Banking* 37(3), 383–401.
- Tallman, E. and West, M. (2022). On entropic tilting and predictive conditioning. Supporting
  material for Tallman and West (2023); arXiv:2207.10013.
- Tallman, E. and West, M. (2023). Bayesian predictive decision synthesis. *JRSS B* 86(2), 340–363.
