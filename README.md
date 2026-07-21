# Mean-reversion at the edges of a flat prior is correct Bayesian behavior

You fit for some quantity (a cluster mass, a redshift) with a Gaussian likelihood
and a flat prior on a bounded interval $[A, B]$. You bin your recovered point estimates
by the *true* value and find that low values come out too high and high values come out
too low: the estimates revert toward the middle of the prior. It looks like shrinkage
you never asked for, or a bug in the inference. It is neither. A correctly calibrated
posterior *must* do this, and the size of the effect is a closed-form expression with no
free parameters. This note derives it and shows it on the cluster mass-velocity
dispersion ($M$-$\sigma$) relation.

The whole argument is analytic. There is no MCMC anywhere in this repository; every
posterior is a truncated normal in closed form.

## Contents

- [Setup](#the-setup): the model, and what the effect looks like.
- [Step 0](#step-0-the-posterior-is-a-truncated-normal): the posterior is exactly a Gaussian truncated to $[A, B]$.
- [Step 1](#step-1-standardize): standardize so the truncation interval becomes $[u, v]$.
- [Step 2](#step-2-the-median-in-probability-space): the median is the midpoint of the endpoints in probability space.
- [Step 3](#step-3-the-sign-the-median-retreats-from-the-nearer-wall): the sign rule, the median always retreats from the nearer wall.
- [Step 4](#step-4-oddness-about-the-midpoint): the bias is odd about the midpoint, forced by symmetry.
- [Step 5](#step-5-monotonicity): every posterior quantile increases with the data.
- [Step 6](#step-6-the-payoff-with-no-integration-over-the-data): the closed-form bias curve, with no integration over the data.
- [Step 7](#step-7-how-big-and-how-fast-it-dies): how big the bias is and how fast it dies away from the wall.

## The setup

True value $Y \sim \mathrm{Uniform}[A, B]$; data $X \mid Y \sim \mathrm{Normal}(Y, s^2)$.
Write the midpoint $m = (A+B)/2$, and let $\phi$, $\Phi$ be the standard normal pdf and
cdf.

![Truncated posterior at three data locations](figures/fig01_truncated_posterior.jpg)

*The posterior (shaded) is the untruncated Gaussian (dashed) with everything outside
$[A,B]$ removed and the rest renormalized. Near a wall the truncation is one-sided, so
the median (red) sits inboard of the data $x$ (dotted); at the midpoint nothing is
removed asymmetrically and the median is unbiased.*

## Step 0: the posterior is a truncated normal

The Gaussian likelihood $p(x \mid y) \propto \exp[-(x-y)^2 / 2s^2]$ is symmetric in
$x$ and $y$. Read as a function of $y$ for fixed data $x$, it is a
$\mathrm{Normal}(x, s^2)$ density. Multiplying by a flat prior on $[A, B]$ and
renormalizing gives, exactly,

$$p(y \mid x) = \frac{\mathrm{Normal}(y; x, s^2)}{\Phi(v) - \Phi(u)}, \qquad y \in [A, B],$$

a $\mathrm{Normal}(x, s^2)$ **truncated to $[A, B]$**. No approximation.

## Step 1: standardize

Let $Z = (Y - x)/s$. The interval $[A, B]$ becomes $[u, v]$ with

$$u = \frac{A - x}{s}, \qquad v = \frac{B - x}{s}, \qquad u < v.$$

The truncated cdf is

$$F(z) = \frac{\Phi(z) - \Phi(u)}{\Phi(v) - \Phi(u)}.$$

## Step 2: the median in probability space

Solve $F(z) = \tfrac12$:

$$\Phi(z) = \frac{\Phi(u) + \Phi(v)}{2}, \qquad
h(x) = \Phi^{-1}\!\left(\frac{\Phi(u) + \Phi(v)}{2}\right), \qquad
\widehat{Y}_{\rm med}(x) = x + s\,h(x).$$

The interpretation is worth stating carefully, because it is the whole intuition.
$\Phi$ is the cumulative-probability coordinate. The available mass does not run from
$0$ to $1$; truncation confines it to levels $\Phi(u)$ through $\Phi(v)$. The median
must halve *that* span, so in probability space it sits at the **midpoint of the two
endpoints**, $(\Phi(u)+\Phi(v))/2$, and the median in $y$ is just that level pulled back
through $\Phi^{-1}$.

![Construction of the median in probability space](figures/fig03_probability_space.jpg)

*Left: the posterior in $y$. Right: the same posterior's cdf. The available mass lies
between the levels $\Phi(u)$ and $\Phi(v)$; the median (red) is the pull-back of their
midpoint through $\Phi^{-1}$.*

## Step 3: the sign, the median retreats from the nearer wall

$\Phi^{-1}$ is increasing with $\Phi^{-1}(\tfrac12) = 0$, so the sign of $h$ is the sign
of its argument minus $\tfrac12$:

$$h(x) > 0 \iff \Phi(u) + \Phi(v) > 1 \iff \Phi(v) > \Phi(-u) \iff v > -u \iff u + v > 0 \iff x < m,$$

using $\Phi(u) = 1 - \Phi(-u)$, then that $\Phi$ is strictly increasing, then
$u + v = 2(m - x)/s$.

In plain terms, $v > -u$ says $(B - x) > (x - A)$: there is more room above the data
point than below it. Truncation removes mass from whichever side is closer to a wall,
and removing mass from below pushes the median up. **The median always retreats from the
nearer wall, that is, toward the middle.** Notice this argument used only that
truncation is asymmetric about $x$; it never used that the likelihood is Gaussian.

![Properties of Phi](figures/fig02_phi_shape.jpg)

*(a) $\Phi$ is increasing and bounded, with $\Phi(0)=\tfrac12$. (b) $\Phi(u)+\Phi(v)$
crosses $1$ exactly at $x=m$, which is the sign rule of Step 3. (c) $\Phi^{-1}(p)$ and
$-\Phi^{-1}(1-p)$ coincide, the antisymmetry that Step 4 uses.*

## Step 4: oddness about the midpoint

Reflect the data through the midpoint, $x' = 2m - x$. Since $2m = A + B$,

$$u' = \frac{A - x'}{s} = -v, \qquad v' = \frac{B - x'}{s} = -u,$$

so the two walls trade places. The probability-space argument maps as

$$\frac{\Phi(-v) + \Phi(-u)}{2} = 1 - \frac{\Phi(u) + \Phi(v)}{2},$$

i.e. $p \mapsto 1 - p$. Because $\Phi^{-1}(1-p) = -\Phi^{-1}(p)$,

$$h(2m - x) = -h(x), \qquad \widehat{Y}_{\rm med}(2m - x) = 2m - \widehat{Y}_{\rm med}(x).$$

This is a consistency requirement, not a discovery: the entire problem is invariant
under $y \mapsto 2m - y$, so its bias curve *has* to be odd about $m$. Combined with
Step 3, the bias is over-prediction at low values and under-prediction at high values,
equal and opposite, vanishing only at $m$.

![The h function and its oddness](figures/fig04_h_function.jpg)

*$h(x)$ crosses zero at $x=m$ and is positive to the left. Overlaying $-h(2m-x)$
(dashed) lands exactly on $h(x)$, the visual proof of Step 4.*

## Step 5: monotonicity

For $x_2 > x_1$ the likelihood ratio

$$\frac{p(y \mid x_2)}{p(y \mid x_1)} \propto \exp\!\left(\frac{(x_2 - x_1)\,y}{s^2}\right)$$

is increasing in $y$. This is the monotone likelihood ratio property; MLR implies
stochastic dominance, which implies that **every** posterior quantile, not just the
median, increases with $x$. So $\widehat{Y}_{\rm med}(x)$ is strictly increasing.

## Step 6: the payoff, with no integration over the data

Medians commute with strictly increasing continuous maps: if $T$ is such a map then
$P(T(X) \le T(c)) = P(X \le c)$, so $T(\mathrm{median}\,X)$ is the median of $T(X)$.
Apply this with $T = \widehat{Y}_{\rm med}$. Given $Y = y$, the data
$X \sim \mathrm{Normal}(y, s^2)$ has median exactly $y$, so

$$\mathrm{median}\big[\,\widehat{Y}_{\rm med} \mid Y = y\,\big]
= \widehat{Y}_{\rm med}(y) = y + s\,h(y),$$

with no integral over $X$ at all. The bias of the recovered median at true value $y$ is

$$\boxed{\;\Delta_{\rm med}(y) = s\,\Phi^{-1}\!\left(\frac{\Phi\!\big((A-y)/s\big) + \Phi\!\big((B-y)/s\big)}{2}\right).\;}$$

This equivariance is special to quantiles: it is why the whole note works with the
posterior median rather than the mean.

![Bias curve with Monte Carlo verification](figures/fig05_bias_curve.jpg)

*The closed-form $\Delta_{\rm med}(y)$ (line) against Monte Carlo (points: draw
$X\sim\mathrm{Normal}(y,s^2)$, apply the posterior median, take the median over draws).
At the wall the bias is $0.6745\,s$.*

## Step 7: how big, and how fast it dies

Take a single lower wall at $A$ with the upper wall far away, and write
$t = (y - A)/s$. Then $\Phi((B-y)/s) \to 1$ and

$$\Delta_{\rm med} = s\,\Phi^{-1}\!\left(\frac{1 + \Phi(-t)}{2}\right).$$

- **At the wall, $t = 0$.** The argument is $\tfrac34$, so
  $\Delta_{\rm med} = s\,\Phi^{-1}(0.75) = 0.6745\,s$, the upper quartile of the standard
  normal. Why: exactly half the data land outside the prior and are folded away, the
  posterior is a half-Gaussian, and the median of a half-Gaussian is the 75th percentile
  of the full one.
- **Far from the wall.** Linearize $\Phi^{-1}(\tfrac12 + \tfrac{\varepsilon}{2}) \approx
  (\varepsilon/2)/\phi(0)$ with $\varepsilon = \Phi(-t)$:

  $$\Delta_{\rm med} \approx s\sqrt{\tfrac{\pi}{2}}\,\Phi(-t) \sim s\sqrt{\tfrac{\pi}{2}}\,\frac{\phi(t)}{t},$$

  so the bias dies like $e^{-t^2/2}$, a Gaussian tail. It is negligible within a couple
  of $s$ of the wall.

| $t$ | 0 | 0.5 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| $\Delta_{\rm med}/s$ | 0.6745 | 0.3969 | 0.2002 | 0.0285 | 0.00169 | 0.00004 |

![Decay of the edge bias](figures/fig06_decay.jpg)

*Log-scale decay of $\Delta_{\rm med}/s$ with distance from the wall. The
$\sqrt{\pi/2}\,\Phi(-t)$ approximation (dashed) is already excellent by $t\sim1$.*

The demonstration on the $M$-$\sigma$ relation is in
[`notebooks/demo.ipynb`](notebooks/demo.ipynb).
