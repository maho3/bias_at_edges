# Mean-reversion at the edges of a flat prior is correct Bayesian behaviour

You fit for some quantity — a cluster mass, a redshift — with a Gaussian likelihood
and a flat prior on a bounded interval $[A, B]$. You bin your recovered point estimates
by the *true* value and find that low values come out too high and high values come out
too low: the estimates revert toward the middle of the prior. It looks like shrinkage
you never asked for, or a bug in the inference. It is neither. A correctly calibrated
posterior *must* do this, and the size of the effect is a closed-form expression with no
free parameters. This note derives it and shows it on the cluster mass–velocity
dispersion ($M$–$\sigma$) relation.

The whole argument is analytic. There is no MCMC anywhere in this repository; every
posterior is a truncated normal in closed form.

## The setup

True value $Y \sim \mathrm{Uniform}[A, B]$; data $X \mid Y \sim \mathrm{Normal}(Y, s^2)$.
Write the midpoint $m = (A+B)/2$, and let $\phi$, $\Phi$ be the standard normal pdf and
cdf.

![Truncated posterior at three data locations](figures/fig01_truncated_posterior.jpg)

*The posterior (shaded) is the untruncated Gaussian (dashed) with everything outside
$[A,B]$ removed and the rest renormalised. Near a wall the truncation is one-sided, so
the median (red) sits inboard of the data $x$ (dotted); at the midpoint nothing is
removed asymmetrically and the median is unbiased.*

## Step 0 — the posterior is a truncated normal

The Gaussian likelihood $p(x \mid y) \propto \exp[-(x-y)^2 / 2s^2]$ is symmetric in
$x$ and $y$. Read as a function of $y$ for fixed data $x$, it is a
$\mathrm{Normal}(x, s^2)$ density. Multiplying by a flat prior on $[A, B]$ and
renormalising gives, exactly,

$$p(y \mid x) = \frac{\mathrm{Normal}(y; x, s^2)}{\Phi(v) - \Phi(u)}, \qquad y \in [A, B],$$

a $\mathrm{Normal}(x, s^2)$ **truncated to $[A, B]$**. No approximation.

## Step 1 — standardise

Let $Z = (Y - x)/s$. The interval $[A, B]$ becomes $[u, v]$ with

$$u = \frac{A - x}{s}, \qquad v = \frac{B - x}{s}, \qquad u < v.$$

The truncated cdf is

$$F(z) = \frac{\Phi(z) - \Phi(u)}{\Phi(v) - \Phi(u)}.$$

## Step 2 — the median in probability space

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

## Step 3 — the sign: the median retreats from the nearer wall

$\Phi^{-1}$ is increasing with $\Phi^{-1}(\tfrac12) = 0$, so the sign of $h$ is the sign
of its argument minus $\tfrac12$:

$$h(x) > 0 \iff \Phi(u) + \Phi(v) > 1 \iff \Phi(v) > \Phi(-u) \iff v > -u \iff u + v > 0 \iff x < m,$$

using $\Phi(u) = 1 - \Phi(-u)$, then that $\Phi$ is strictly increasing, then
$u + v = 2(m - x)/s$.

In plain terms, $v > -u$ says $(B - x) > (x - A)$: there is more room above the data
point than below it. Truncation removes mass from whichever side is closer to a wall,
and removing mass from below pushes the median up. **The median always retreats from the
nearer wall — that is, toward the middle.** Notice this argument used only that
truncation is asymmetric about $x$; it never used that the likelihood is Gaussian.

![Properties of Phi](figures/fig02_phi_shape.jpg)

*(a) $\Phi$ is increasing and bounded, with $\Phi(0)=\tfrac12$. (b) $\Phi(u)+\Phi(v)$
crosses $1$ exactly at $x=m$, which is the sign rule of Step 3. (c) $\Phi^{-1}(p)$ and
$-\Phi^{-1}(1-p)$ coincide — the antisymmetry that Step 4 uses.*

## Step 4 — oddness about the midpoint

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
(dashed) lands exactly on $h(x)$ — the visual proof of Step 4.*

## Step 5 — monotonicity

For $x_2 > x_1$ the likelihood ratio

$$\frac{p(y \mid x_2)}{p(y \mid x_1)} \propto \exp\!\left(\frac{(x_2 - x_1)\,y}{s^2}\right)$$

is increasing in $y$. This is the monotone likelihood ratio property; MLR implies
stochastic dominance, which implies that **every** posterior quantile — not just the
median — increases with $x$. So $\widehat{Y}_{\rm med}(x)$ is strictly increasing.

## Step 6 — the payoff, with no integration over the data

Medians commute with strictly increasing continuous maps: if $T$ is such a map then
$P(T(X) \le T(c)) = P(X \le c)$, so $T(\mathrm{median}\,X)$ is the median of $T(X)$.
Apply this with $T = \widehat{Y}_{\rm med}$. Given $Y = y$, the data
$X \sim \mathrm{Normal}(y, s^2)$ has median exactly $y$, so

$$\mathrm{median}\big[\,\widehat{Y}_{\rm med} \mid Y = y\,\big]
= \widehat{Y}_{\rm med}(y) = y + s\,h(y),$$

with no integral over $X$ at all. The bias of the recovered median at true value $y$ is

$$\boxed{\;\Delta_{\rm med}(y) = s\,\Phi^{-1}\!\left(\frac{\Phi\!\big((A-y)/s\big) + \Phi\!\big((B-y)/s\big)}{2}\right).\;}$$

This equivariance is special to quantiles — it is why the whole note works with the
posterior median rather than the mean.

![Bias curve with Monte Carlo verification](figures/fig05_bias_curve.jpg)

*The closed-form $\Delta_{\rm med}(y)$ (line) against Monte Carlo (points: draw
$X\sim\mathrm{Normal}(y,s^2)$, apply the posterior median, take the median over draws).
At the wall the bias is $0.6745\,s$.*

## Step 7 — how big, and how fast it dies

Take a single lower wall at $A$ with the upper wall far away, and write
$t = (y - A)/s$. Then $\Phi((B-y)/s) \to 1$ and

$$\Delta_{\rm med} = s\,\Phi^{-1}\!\left(\frac{1 + \Phi(-t)}{2}\right).$$

- **At the wall, $t = 0$.** The argument is $\tfrac34$, so
  $\Delta_{\rm med} = s\,\Phi^{-1}(0.75) = 0.6745\,s$, the upper quartile of the standard
  normal. Why: exactly half the data land outside the prior and are folded away, the
  posterior is a half-Gaussian, and the median of a half-Gaussian is the 75th percentile
  of the full one.
- **Far from the wall.** Linearise $\Phi^{-1}(\tfrac12 + \tfrac{\varepsilon}{2}) \approx
  (\varepsilon/2)/\phi(0)$ with $\varepsilon = \Phi(-t)$:

  $$\Delta_{\rm med} \approx s\sqrt{\tfrac{\pi}{2}}\,\Phi(-t) \sim s\sqrt{\tfrac{\pi}{2}}\,\frac{\phi(t)}{t},$$

  so the bias dies like $e^{-t^2/2}$ — a Gaussian tail. It is negligible within a couple
  of $s$ of the wall.

| $t$ | 0 | 0.5 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| $\Delta_{\rm med}/s$ | 0.6745 | 0.3969 | 0.2002 | 0.0285 | 0.00169 | 0.00004 |

![Decay of the edge bias](figures/fig06_decay.jpg)

*Log-scale decay of $\Delta_{\rm med}/s$ with distance from the wall. The
$\sqrt{\pi/2}\,\Phi(-t)$ approximation (dashed) is already excellent by $t\sim1$.*

## What to do about it

The bias is a property of the *boundary*, not of the estimator, so the fix is to keep
the boundary away from where you report results.

- **Extend the training/prior range past the region you will test on.** If you need
  unbiased estimates over $[A, B]$, put the prior walls a buffer of a few $s$ outside it.
  From the table, a buffer of $t$ knocks the residual median bias down to:

  | buffer $t$ (in $s$) | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|
  | residual $\Delta_{\rm med}/s$ | 0.20 | 0.029 | 0.0017 | 0.00004 |

  Two $s$ removes all but $\sim3\%$ of $s$; three removes all but $\sim0.2\%$. Choose the
  buffer from your tolerance and your $s$.
- **Check coverage binned by the true value, not globally.** Step 4 forces the bias to
  be antisymmetric about $m$, so a diagnostic that averages over the whole prior cancels
  the two edges against each other and reports everything as fine. The demonstration
  notebook shows exactly this: global 68% coverage comes out correct while the edge bins
  are visibly off.

The demonstration on the $M$–$\sigma$ relation, including the fix and the coverage
diagnostic, is in [`notebooks/demo.ipynb`](notebooks/demo.ipynb).

## Further reading

- **Regression dilution / attenuation.** The same measurement-error geometry that
  flattens fitted slopes. Kelly (2007), *ApJ* 665, 1489, on Bayesian regression with
  measurement error in astronomy; Andreon & Hurn (2013), *Statistical Analysis and Data
  Mining* 6, 15, a survey of regression in astronomy.
- **Eddington bias.** Eddington (1913), *MNRAS* 73, 359 — the classic statement of how a
  steep true distribution plus measurement scatter biases recovered quantities near a
  boundary.
- **Photometric redshifts.** Flat-prior or bounded training sets produce edge bias at the
  low- and high-$z$ ends as a standing issue in the photo-$z$ literature; see the reviews
  and template/machine-learning method papers there for the boundary behaviour.