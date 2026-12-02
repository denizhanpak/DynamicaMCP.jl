# DynamicaMCP tutorial: analysing dynamical systems by asking an assistant

This tutorial shows how to use DynamicaMCP from an AI assistant such as Claude Code. You
describe a model in words and ask questions about it. The assistant turns the model into a
JSON specification, calls the Dynamica tools, and reads the results back to you.

Three models are covered, each adding tools and bifurcation types:

| Model | Dimension | Tools used | What it shows |
|---|---|---|---|
| Cubic `x' = -x³ + d·x + c` | 1D | `equilibria`, `equilibrium_branches`, `bifurcation_curves` | folds, hysteresis, a cusp |
| Competitive generalized Lotka–Volterra (GLV) | 2D | `equilibria`, `equilibrium_branches` | coexistence vs. exclusion, transcritical bifurcations |
| 3-neuron ring CTRNN | 3D | all four, including `limit_cycle` | Hopf bifurcation, limit cycles, Floquet stability, a Bautin point |

Every result below was produced by the tools themselves. Long outputs are trimmed (`…`) and
numbers are rounded for readability.

---

## 0. Setup

Install the dependencies. Dynamica.jl must be checked out next to this repository
(`../Dynamica.jl`):

```sh
cd DynamicaMCP.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Register the server with Claude Code (run from the `DynamicaMCP.jl` folder):

```sh
claude mcp add -s user dynamica -- julia --project=$PWD $PWD/bin/server.jl
```

Start a new Claude Code session and run `/mcp`. `dynamica` should be listed with six tools (the four analysis tools below, plus the plotting tools `flow_plot` and `phase_portrait`):
`equilibria`, `equilibrium_branches`, `limit_cycle` and `bifurcation_curves`. The first call
in a session takes longer while Julia compiles; later calls are fast.

### How a model is described

Every tool takes a `model` argument:

```json
{
  "states":     [{"name": "x", "min": -5, "max": 5}],
  "parameters": [{"name": "c", "min": -5, "max": 5, "value": 0},
                 {"name": "d", "min": -5, "max": 5, "value": 5}],
  "rhs":        ["-x^3 + d*x + c"]
}
```

- **`states`**: each state's `min`/`max` defines the *box* the tools search in. Equilibria
  outside it are not reported, and continuation stops when a branch leaves it.
- **`parameters`**: `min`/`max` is the range swept by continuation tools; `value` is the
  current value used by `equilibria` and `limit_cycle`.
- **`rhs`**: one expression per state, in the same order. Only numbers, `+ - * / ^`, `pi`
  and `exp log log10 sqrt abs sin cos tan asin acos atan sinh cosh tanh` are allowed, so a
  model cannot run arbitrary code. Names `u` and `p` are reserved.

You never have to write this JSON yourself; describing the model in words is enough. It
helps to say which ranges you care about.

---

## 1. The cubic: folds, hysteresis and a cusp

### 1.1 Steady states

> **You:** Take the 1D system x' = −x³ + d·x + c with x in [−5, 5], c and d in [−5, 5].
> At c = 0, d = 5, what are the steady states and are they stable?

The assistant calls **`equilibria`** with the model above. Result:

```json
{"parameters": {"c": 0.0, "d": 5.0}, "count": 3,
 "equilibria": [
   {"state": {"x": -2.236}, "stability": "stable",   "type": "node", "eigenvalues": [{"re": -10.0, "im": 0.0}]},
   {"state": {"x":  0.0},   "stability": "unstable", "type": "node", "eigenvalues": [{"re":   5.0, "im": 0.0}]},
   {"state": {"x":  2.236}, "stability": "stable",   "type": "node", "eigenvalues": [{"re": -10.0, "im": 0.0}]}]}
```

The system is **bistable**: two stable equilibria at x = ±√5 are separated by an unstable
one at 0. The search uses interval Newton, so these are *all* the equilibria in the box, not
just the ones a few starting guesses happened to find.

### 1.2 Varying one parameter

> **You:** How do the steady states change as c goes from −5 to 5?

The assistant calls **`equilibrium_branches`** with `"parameter": "c"`. Result (trimmed):

```json
{"summary": {"n_branches": 1, "bifurcations": {"fold": 2}, "text": "1 equilibrium branch; 2 fold"},
 "branches": [{
   "special_points": [
     {"type": "fold", "parameter":  4.303, "state": {"x": -1.291}},
     {"type": "fold", "parameter": -4.303, "state": {"x":  1.30}}],
   "points": {"parameter": […], "states": {"x": […]}, "stable": […], "n_unstable": […]}}]}
```

The equilibrium curve is an S shape with two **folds** (saddle-node bifurcations) at
c ≈ ±4.303. That matches the analytic value ±2(d/3)^{3/2}. Between the folds there are three
equilibria; outside them only one. Sweeping c up and then back down, the system jumps
between the upper and lower stable branches at different values of c: this is
**hysteresis**. The `points` columns (`parameter`, `states.x`, `stable`) are what you would
plot to draw the diagram.

### 1.3 Varying two parameters

> **You:** Where in the (c, d) plane is the system bistable?

The assistant calls **`bifurcation_curves`** with `"parameters": ["c", "d"]`. Result
(trimmed):

```json
{"summary": {"curves": {"fold": 1}, "codim2_points": {"cusp": 1}},
 "curves": [{"kind": "fold", "points": [{"c": -4.303, "d": 5.0}, {"c": -0.510, "d": 1.206},
                                        {"c": 0.0, "d": 0.0}, …, {"c": 2.950, "d": 3.888}, {"c": 4.303, "d": 5.0}]}],
 "codim2_points": [{"kind": "cusp", "c": 0.0, "d": 0.0, "state": {"x": 0.0}}]}
```

The fold points from 1.2 trace one curve, the wedge 27c² = 4d³. Its two arms meet at a
**cusp** at the origin. Inside the wedge (d > 0, between the two arms) the system is
bistable; outside it there is a single equilibrium. The cusp is the *organizing centre*
where bistability is born.

---

## 2. Competitive Lotka–Volterra: coexistence and exclusion

Two species compete for resources:

  x' = x(1 − x − a12·y),  y' = y(1 − y − a21·x)

`a12` is the effect of species y on x, and `a21` the reverse.

> **You:** Two competing species, x' = x(1 − x − a12·y), y' = y(1 − y − a21·x). Populations
> between 0 and 1.5 (let the box go slightly negative so the axes are inside it), a12 and
> a21 in [0, 2]. With weak competition, a12 = a21 = 0.5, what happens?

The model the assistant builds:

```json
{"states":     [{"name": "x", "min": -0.1, "max": 1.5}, {"name": "y", "min": -0.1, "max": 1.5}],
 "parameters": [{"name": "a12", "min": 0, "max": 2, "value": 0.5},
                {"name": "a21", "min": 0, "max": 2, "value": 0.5}],
 "rhs": ["x*(1 - x - a12*y)", "y*(1 - y - a21*x)"]}
```

> **Why −0.1?** The extinction equilibria lie *on* the axes (x = 0 or y = 0). Extending the
> box slightly below 0 keeps them strictly inside it, so the search and continuation treat
> them like any other equilibrium.

### 2.1 Weak competition: coexistence

**`equilibria`** returns four equilibria:

| state (x, y) | stability | eigenvalues |
|---|---|---|
| (0, 0) | unstable | 1, 1 |
| (1, 0) | saddle | −1, 0.5 |
| (0, 1) | saddle | −1, 0.5 |
| (0.667, 0.667) | **stable** | −1, −0.333 |

Both species survive at the **coexistence** equilibrium. Each single-species state is a
saddle: the absent species can invade (eigenvalue +0.5).

### 2.2 Strong competition: founder control

> **You:** And with strong competition, a12 = a21 = 1.5?

| state (x, y) | stability | eigenvalues |
|---|---|---|
| (0, 0) | unstable | 1, 1 |
| (1, 0) | **stable** | −1, −0.5 |
| (0, 1) | **stable** | −1, −0.5 |
| (0.4, 0.4) | saddle | −1, 0.2 |

Now the roles are swapped. Both exclusion states are stable and coexistence is a saddle,
whose stable manifold separates the two basins. Whichever species starts with the advantage
wins (**founder control**).

### 2.3 What happens in between

> **You:** Keeping a21 = 0.5, how does the outcome change as a12 increases from 0 to 2?

The assistant calls **`equilibrium_branches`** with `"parameter": "a12"`. Summary: `"4
equilibrium branches; 1 transcritical"`. The four branches are:

- **(0, 0)**: unstable for all a12.
- **(1, 0)**: a saddle for all a12, so y can always invade a lone x.
- **(0, 1)**: a saddle for a12 < 1 and **stable for a12 > 1**.
- **Coexistence**: stable for a12 < 1. At a12 ≈ 1.000 it runs into (0, 1) at a
  **transcritical** bifurcation (`"type": "transcritical", "parameter": 1.000, "state":
  {"x": 0, "y": 1}`). Past that point it continues with x < 0, which is biologically
  meaningless, so the branch stops at the edge of the box.

In a transcritical bifurcation two equilibria pass through each other and **exchange
stability**. Here, as soon as y's effect on x exceeds x's self-limitation (a12 > 1), x is
**competitively excluded** and y wins.

> **Note:** a 2D Lotka–Volterra system cannot have an isolated limit cycle, so there is no
> point calling `limit_cycle` here. Oscillations need the third model.

---

## 3. A 3-neuron CTRNN: oscillations

A continuous-time recurrent neural network (CTRNN) with three neurons in a ring, where each
neuron inhibits the next (weight `w < 0`) and optionally excites itself (weight `s ≥ 0`). All
neurons have the same bias `theta`:

  yᵢ' = −yᵢ + s·σ(yᵢ + θ) + w·σ(yᵢ₋₁ + θ),  σ(z) = 1/(1 + e^{−z})

There is no built-in sigmoid, so the assistant writes σ out with `exp`:

```json
{"states": [{"name": "y1", "min": -25, "max": 25},
            {"name": "y2", "min": -25, "max": 25},
            {"name": "y3", "min": -25, "max": 25}],
 "parameters": [{"name": "w",     "min": -20, "max": 0,  "value": -20},
                {"name": "s",     "min": 0,   "max": 10, "value": 0},
                {"name": "theta", "min": 0,   "max": 20, "value": 10}],
 "rhs": ["-y1 + s/(1 + exp(-(y1 + theta))) + w/(1 + exp(-(y3 + theta)))",
         "-y2 + s/(1 + exp(-(y2 + theta))) + w/(1 + exp(-(y1 + theta)))",
         "-y3 + s/(1 + exp(-(y3 + theta))) + w/(1 + exp(-(y2 + theta)))"]}
```

### 3.1 Steady states

> **You:** Here's a ring of three CTRNN neurons, each inhibiting the next with weight w = −20,
> no self-connection, bias 10. Does it settle down?

**`equilibria`** finds a single equilibrium:

```json
{"state": {"y1": -10.0, "y2": -10.0, "y3": -10.0}, "stability": "saddle", "type": "mixed",
 "eigenvalues": [{"re": -6.0, "im": 0.0}, {"re": 1.5, "im": 4.330}, {"re": 1.5, "im": -4.330}]}
```

The only equilibrium is an **unstable spiral** in two directions (complex pair with positive
real part), so trajectories spiral away from it while staying bounded. That is the signature
of a limit cycle.

### 3.2 Finding the limit cycle

> **You:** Is there an oscillation? What's its period and is it stable?

The assistant calls **`limit_cycle`**. The tool integrates past the transient, estimates the
period, refines the orbit with orthogonal collocation, and computes Floquet multipliers.
Result (trimmed):

```json
{"found": true, "period": 3.257, "stable": true, "stability": "stable",
 "floquet_multipliers": [1.0, 0.0419, 0.00136],
 "amplitude": {"y1": {"min": -15.73, "max": -4.27}, "y2": {"min": -15.73, "max": -4.27}, "y3": {"min": -15.73, "max": -4.27}},
 "orbit": {"t":  [0.0,    0.814,  1.629,  2.443,  3.257],
           "y1": [-14.13, -12.89, -5.87,  -7.11,  -14.13],
           "y2": [-10.02, -4.56,  -9.98,  -15.44, -10.02],
           "y3": [-4.60,  -12.33, -15.40, -7.67,  -4.60]}}
```

How to read it:

- One multiplier is always ≈ 1 (the shift along the orbit). All the others have modulus < 1,
  so the cycle is **stable**: nearby trajectories converge to it, and quickly (0.04 per
  period).
- All three neurons swing over the same range. The `orbit` shows them peaking in turn,
  about a third of a period apart: a **travelling wave** around the ring.
- The `orbit` samples (raise `max_points` for more) are what you would plot to draw the
  cycle.

### 3.3 Where the oscillation starts

> **You:** How strong does the inhibition need to be for the ring to oscillate?

The assistant first calls **`equilibrium_branches`** with `"parameter": "w"`:

```json
{"summary": {"text": "1 equilibrium branch; 1 hopf"},
 "branches": [{"special_points": [
   {"type": "hopf", "parameter": -11.369, "criticality": "supercritical", "frequency": 1.732,
    "state": {"y1": -8.78, "y2": -8.78, "y3": -8.78}}]}]}
```

The equilibrium is stable for weak inhibition (w > −11.37) and loses stability at a
**supercritical Hopf bifurcation** at w ≈ −11.37. *Supercritical* means a small *stable*
cycle is born there and grows as w decreases. The frequency ω = 1.732 = √3 predicts a period
of about 2π/ω ≈ 3.63 at onset.

To follow the cycle itself, the assistant calls **`limit_cycle`** with `"parameter": "w"`.
This takes about 10 s:

| w | period | stable | y1 range |
|---|---|---|---|
| −20.00 | 3.257 | yes | −15.73 … −4.27 |
| −18.22 | 3.336 | yes | −14.64 … −4.27 |
| −15.93 | 3.536 | yes | −13.25 … −4.39 |
| −12.94 | 3.798 | yes | −11.18 … −5.77 |
| −11.37 | 3.628 | yes | −8.785 … −8.773 |

`branch_special_points`: `"Hopf bifurcation: the cycle shrinks to an equilibrium at w ≈ -11.37"`.

The cycle shrinks to zero amplitude at the Hopf point, with the period predicted there, and
it stays stable all along. These are the hallmarks of a supercritical Hopf bifurcation.

### 3.4 Adding self-excitation: a Bautin point

> **You:** What changes if each neuron also excites itself? Map the (w, s) plane.

The assistant calls **`bifurcation_curves`** with `"parameters": ["w", "s"]` (about 10 s):

```json
{"summary": {"curves": {"hopf": 1}, "codim2_points": {"bautin": 1}},
 "codim2_points": [{"kind": "bautin", "w": -14.22, "s": 5.92,
                    "state": {"y1": -7.61, "y2": -7.61, "y3": -7.61}}]}
```

The Hopf curve runs across the plane, and along it the Hopf bifurcation changes type at a
**Bautin** (generalized Hopf) point at (w, s) ≈ (−14.2, 5.9). Below it (s < 5.9) the Hopf is
supercritical, as in 3.3. Above it the Hopf is **subcritical**, which you can confirm by
asking for the branches at s = 8:

```json
{"type": "hopf", "parameter": -15.90, "criticality": "subcritical", "frequency": 0.863}
```

With a subcritical Hopf, the cycle born at the bifurcation is *unstable*, and a stable
large-amplitude cycle coexists with the stable rest state over a range of w. Strong
self-excitation therefore makes the ring **bistable between rest and oscillation**. A
transient input can switch it on, and it then keeps oscillating.

---

## 4. Tips

- **Pick the box deliberately.** It decides which equilibria exist, where continuation stops,
  and where `limit_cycle` starts integrating (by default, around its centre).
- **Start with `equilibria`.** The stability types tell you what to try next: folds and
  bistability → `equilibrium_branches`; unstable spirals → `limit_cycle`.
- **Missing branches or curves?** Ask for `interior_grid` 3–5 (`equilibrium_branches`,
  `bifurcation_curves`). This seeds continuation from interior parameter values, which
  catches isolas and closed curves.
- **Jagged curves or skipped bifurcations?** Lower `max_step`.
- **`limit_cycle` only finds attracting cycles by forward integration.** To reach an
  unstable cycle, follow a stable cycle's branch with `parameter`, or give `period_guess` and
  an `initial_state` on the cycle. For slow oscillations, raise `integration_time`.
- **Errors are messages, not crashes.** A typo in an expression or an unknown parameter name
  comes back as an error the assistant can read and fix.
