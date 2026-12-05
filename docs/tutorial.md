# DynamicaMCP tutorial: analysing dynamical systems by asking an assistant

This tutorial shows how to use DynamicaMCP from an AI assistant such as Claude Code. You
describe a model in words and ask questions about it. The assistant turns the model into a
JSON specification, calls the Dynamica tools, and reads the results back to you.

Three models are covered, each adding tools and bifurcation types, and section 4 then draws
whole parameter charts:

| Model | Dimension | Tools used | What it shows |
|---|---|---|---|
| Cubic `x' = -x³ + d·x + c` | 1D | `equilibria`, `equilibrium_branches`, `bifurcation_curves` | folds, hysteresis, a cusp |
| Competitive generalized Lotka–Volterra (GLV) | 2D | `equilibria`, `equilibrium_branches` | coexistence vs. exclusion, transcritical bifurcations |
| 3-neuron ring CTRNN | 3D | `equilibria`, `equilibrium_branches`, `limit_cycle`, `bifurcation_curves` | Hopf bifurcation, limit cycles, Floquet stability, a Bautin point |
| Single loop (section 4), then the CTRNN again | 2D, 3D | `parameter_chart`, `cycle_end_curves`, `limit_cycle` | homoclinic and SNIC curves and where one cycle ends, regions labelled by their attractors |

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
claude mcp add -s user dynamica -- julia --threads=auto --project=$PWD $PWD/bin/server.jl
```

`--threads=auto` lets the region census (`chart_regions`, `parameter_chart`) use all cores;
on one thread it is about 3× slower.

Start a new Claude Code session and run `/mcp`. `dynamica` should be listed with nine tools:
six analysis tools, `equilibria`, `equilibrium_branches`, `limit_cycle`, `bifurcation_curves`,
`chart_regions` and `cycle_end_curves`, and three plotting tools, `flow_plot`,
`phase_portrait` and `parameter_chart`. The first call in a session takes longer while Julia
compiles; later calls are fast.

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
 "curves": [{"kind": "fold", "points": [{"c": -4.303, "d": 5.0}, {"c": -1.255, "d": 2.199}, {"c": -0.1603, "d": 0.5577},
                                        {"c": 1.7e-5, "d": 0.0013}, …, {"c": 3.903, "d": 4.685}, {"c": 4.303, "d": 5.0}]}],
 "codim2_points": [{"kind": "cusp", "c": -1.0e-9, "d": 1.9e-6, "state": {"x": 0.0008}}]}
```

The fold points from 1.2 trace one curve, the wedge 27c² = 4d³. Its two arms meet at a
**cusp** at the origin (located to within 2e-6 in d). Inside the wedge (d > 0, between the two arms) the system is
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
This takes about 2 s once compiled (27 s for the first branch followed in a session):

| w | period | stable | y1 range |
|---|---|---|---|
| −20.00 | 3.257 | yes | −15.73 … −4.27 |
| −18.50 | 3.319 | yes | −14.81 … −4.26 |
| −15.80 | 3.550 | yes | −13.17 … −4.41 |
| −13.18 | 3.793 | yes | −11.37 … −5.55 |
| −11.37 | 3.628 | yes | −8.801 … −8.758 |

`branch_special_points`: `"Hopf bifurcation: the cycle shrinks to an equilibrium at w ≈ -11.37"`,
and `cycle_ends` is empty: at the other end the branch reaches the edge of the w range, with the
period still near 3.3.

The cycle shrinks to zero amplitude at the Hopf point, with the period predicted there, and
it stays stable all along. These are the hallmarks of a supercritical Hopf bifurcation.

### 3.4 Adding self-excitation: a Bautin point

> **You:** What changes if each neuron also excites itself? Map the (w, s) plane.

The assistant calls **`bifurcation_curves`** with `"parameters": ["w", "s"]` (about 30 s the
first time, compiling; under a second after that):

```json
{"summary": {"curves": {"fold": 6, "hopf": 1}, "codim2_points": {"bautin": 1, "bogdanov-takens": 1, "cusp": 1}},
 "codim2_points": [{"kind": "bautin", "w": -14.22, "s": 5.919, "state": {"y1": -7.608, "y2": -7.608, "y3": -7.608}},
                   {"kind": "bogdanov-takens", "w": -15.13, "s": 8.075, "state": {"y1": -11.77, "y2": 5.877, "y3": -8.221}},
                   {"kind": "cusp", "w": -15.14, "s": 8.083, "state": {"y1": -11.72, "y2": 5.778, "y3": -8.222}}]}
```

The Hopf curve runs across the plane, and along it the Hopf bifurcation changes type at a
**Bautin** (generalized Hopf) point at (w, s) ≈ (−14.2, 5.9). The fold curves belong to
asymmetric equilibria (y1, y2 and y3 all different), which exist only in the top-left corner
of the plane; section 4.3 draws them. A Bogdanov–Takens point and a cusp sit next to each other
on them at (w, s) ≈ (−15.13, 8.08). Below it (s < 5.9) the Hopf is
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

## 4. The whole chart at once: `parameter_chart`

`bifurcation_curves` gives the local curves of a parameter plane, but not where limit cycles
end, nor what each region contains. **`parameter_chart`** puts three computations on one
picture: the fold and Hopf curves (`bifurcation_curves`), the curves on which cycles end at a
homoclinic loop or a saddle-node (`cycle_end_curves`), and the regions shaded and labelled by
their attractors (`chart_regions`). It returns a PNG and a JSON summary of what is drawn.

### 4.1 A model whose chart is known

Before trusting a picture of an unknown system, try one whose answer is known. In this planar
system a single loop is pinched by a saddle-node:

  x' = x·(s + x − x² − y²) − 3y·(w − y),  y' = y·(s + x − x² − y²) + 3x·(w − y)

Its chart can be worked out by hand. The origin has a Hopf bifurcation at s = 0. A pair of
equilibria (a node and a saddle) is born on the fold s = w² − 1/4. The cycle born at the Hopf
line dies at a homoclinic loop on s = 1 − √(1 − w²) for |w| < √3/2. That curve touches the fold
at (s, w) = (1/2, ±√3/2), and beyond that point the fold itself destroys the cycle: a SNIC.

> **You:** Here's a planar system [the equations above], x in [−1.5, 2], y in [−1.5, 1.5],
> s in [−0.45, 0.9], w in [−1.1, 1.1]. Draw its (s, w) chart.

```json
{"states": [{"name": "x", "min": -1.5, "max": 2}, {"name": "y", "min": -1.5, "max": 1.5}],
 "parameters": [{"name": "s", "min": -0.45, "max": 0.9}, {"name": "w", "min": -1.1, "max": 1.1}],
 "rhs": ["x*(s + x - (x^2 + y^2)) - 3*y*(w - y)", "y*(s + x - (x^2 + y^2)) + 3*x*(w - y)"]}
```

The assistant calls **`parameter_chart`** with `"parameters": ["s", "w"]` and the defaults
(a 25 × 25 region grid, 21 lines in each of the two cycle-end sweeps). The summary (trimmed):

```json
{"curves": {"fold": 1, "hopf": 2},
 "codim2_points": [{"kind": "double-zero", "s": 0.0, "w": 6.9e-6}],
 "cycle_ends": {"curve_count": 1, "point_count": 46, "points_by_kind": {"homoclinic": 28, "snic": 18},
   "runs": [{"kind": "snic",       "from": {"s": 0.9, "w": -1.072},    "to": {"s": 0.495, "w": -0.8631}},
            {"kind": "homoclinic", "from": {"s": 0.4275, "w": -0.8199}, "to": {"s": 0.4275, "w": 0.8199}},
            {"kind": "snic",       "from": {"s": 0.495, "w": 0.8631},   "to": {"s": 0.9, "w": 1.072}}]},
 "regions": [
   {"id": 1, "label": "1 stable eq", "detail": "", "point": {"s": -0.2813, "w": -0.825}, "area_fraction": 0.2752},
   {"id": 2, "label": "1 cycle", "detail": "1 unstable eq", "point": {"s": 0.1688, "w": -0.9167}, "area_fraction": 0.0848},
   {"id": 3, "label": "1 stable eq", "detail": "1 saddle, 1 unstable eq", "point": {"s": 0.45, "w": 0.0}, "area_fraction": 0.4512},
   {"id": 4, "label": "1 stable eq + 1 cycle", "detail": "1 saddle, 1 unstable eq", "point": {"s": 0.1688, "w": -0.6417},
    "area_fraction": 0.0096, "marked_by": "R4"},
   {"id": 5, "label": "2 stable eq", "detail": "1 saddle", "point": {"s": -0.1688, "w": 0.0}, "area_fraction": 0.0448},
   …],
 "region_key": {"R4": "1 stable eq + 1 cycle (1 saddle, 1 unstable eq)", "R6": "…the same…"},
 "notes": ["cycle-end sweep: following s: no cycle end on the line(s) w = -1.1, 1.1: the cycle branches reach the edge of the followed parameter's range before their period blows up; …",
           "25 grid point(s) have a non-hyperbolic equilibrium (they lie on a fold/Hopf curve) and belong to no region (id 0)"]}
```

What the picture shows: s runs across, w up. The fold is a black parabola opening to the right,
with its vertex at s = −0.25. The grey Hopf line s = 0 runs from bottom to top (reported as two
curves that meet at the origin, where the tool marks a DZ point: the linearization vanishes
there, a double zero eigenvalue with no Jordan block, so it is not a Bogdanov–Takens point; the
s coordinate, computed as 4e-17, is reported as 0). The homoclinic curve is an orange dashed arc
from about (0.49, −0.86) through the origin to (0.49, 0.86), lying just inside the fold; at each
end it joins a wide green band on the fold, the SNIC, which runs out to the edge of the chart at
(0.9, ±1.07). The shading has five colours: left of the Hopf line, "1 stable eq" outside the
fold and "2 stable eq (1 saddle)" inside it; right of it, "1 cycle (1 unstable eq)" above and
below the fold, and "1 stable eq (1 saddle, 1 unstable eq)" filling the inside of the fold. The
thin band between the fold and the homoclinic arc, where the node and the cycle coexist, is
only one or two grid cells wide; it is marked R4 and R6, explained in the caption under the
legend. A one-cell white column runs along s = 0: those grid points lie exactly on the Hopf
line (the note says so).

Everything agrees with the hand calculation. Some of the 46 points (the tool prints 10 digits):

| w | `s` from the tool | kind | exact |
|---|---|---|---|
| 0.11 | 0.006068483091 | homoclinic | 1 − √(1 − w²) = 0.006068413 |
| 0.44 | 0.1020022271 | homoclinic | 0.1020022272 |
| 0.77 | 0.3619561143 | homoclinic | 0.3619561144 |
| 0.88 | 0.5244 | SNIC | w² − 1/4 = 0.5244 |
| 0.99 | 0.7301 | SNIC | 0.7301 |

The change from homoclinic to SNIC is placed between w = 0.8199 and 0.8631, next to the exact
√3/2 ≈ 0.866. At w = 0.8631, just below √3/2, the end is reported as a SNIC: there the homoclinic
loop and the fold lie only 2.5e-5 apart in s, and the point is on the fold to 3e-11. The region
labels match the exact chart at every representative point, and the region between the fold and
the homoclinic arc has the expected "1 stable eq + 1 cycle".

### 4.2 The numbers behind the dashed curve

> **You:** Give me the homoclinic curve itself.

The assistant calls **`cycle_end_curves`** with the same model and parameters. By default it
runs two sweeps: one samples w on 21 lines and follows the cycle in s on each, the other samples
s and follows the cycle in w, each until the period passes 80. The two are merged into one
curve, and the SNIC runs are extended along the fold. Result (trimmed):

```json
{"followed": "both",
 "summary": {"curve_count": 1, "point_count": 46, "points_by_kind": {"homoclinic": 28, "snic": 18}},
 "curves": [{"kinds": [{"kind": "snic", "points": 9}, {"kind": "homoclinic", "points": 28}, {"kind": "snic", "points": 9}],
             "points": [{"s": 0.9, "w": -1.072380529, "kind": "snic", "followed": "w", "period": 80.28, "error_estimate": 1.1e-6},
                        …,
                        {"s": 0.006068483091, "w": -0.11, "kind": "homoclinic", "followed": "s", "period": 80.18, "error_estimate": 4.6e-7},
                        {"s": 0.006068483091, "w": 0.11, "kind": "homoclinic", "followed": "s", "period": 80.18, "error_estimate": 4.6e-7},
                        …]}],
 "notes": ["following s: no cycle end on the line(s) w = -1.1, 1.1: the cycle branches reach the edge of the followed parameter's range before their period blows up; the cycle branches turn back before their period blows up",
           "following s: no cycle end on the line(s) w = 0.0: no limit cycle was found (…)",
           "following w: no cycle end on the line(s) s = -0.45, -0.3825, -0.315, -0.2475, -0.18, -0.1125, -0.045: no limit cycle was found (…)",
           "SNIC run ends at its last sweep point (s, w) = (0.495, -0.863134): a SNIC along the fold toward the next sweep line at (s, w) = (0.4275, -0.822749) was not verified: the line s = 0.478147 has no SNIC at a saddle-node of this fold (its ends: homoclinic)", …]}
```

The sweep following s has an end on 18 of its 21 lines: on w = 0 the origin has no Hopf point
(its eigenvalues s ± 3wi are real there) and no cycle, and on w = ±1.1 the fold lies beyond
s = 0.9. The sweep following w has two ends (at ±w) on each of its 14 lines s = 0.0225 … 0.9;
the 7 lines with s < 0 have no cycle. Homoclinic points are extrapolated from the growth of the period,
SNIC points are snapped onto the fold, and `error_estimate` says how far each estimate moved.
The SNIC points agree with the fold to 1e-9 and most homoclinic points with the circle to
1e-10. Next to the degenerate point at the origin the extrapolation converges more slowly: at
w = ±0.11 the error is 7e-8, about 1e-5 of the value, and the error estimate (4.6e-7) is larger
to match; at w = ±0.82, next to the fold, the error is 1.4e-8 (estimate 2.4e-7). The call took
2.5 minutes in a fresh session; once compiled the two sweeps take about 75 s (the cycle-end
stage of `parameter_chart` in 4.4).

The same machinery answers for a single cycle. Following one with **`limit_cycle`** and a
`"parameter"` reports where its branch ends and how:

> **You:** At w = 0.5, start at s = 0.05 near the origin and follow the cycle in s.

The assistant calls `limit_cycle` with `"parameter": "s"` and `"initial_state": {"x": 0.1}`
(at s = 0.05 the node inside the fold attracts the starts around the box centre). In about 4 s
(24 s the first time in a session):

```json
{"period": 4.917, "branch_special_points": [
   "Hopf bifurcation: the cycle shrinks to an equilibrium at s ≈ 1.019e-5",
   "homoclinic bifurcation: the cycle ends at a homoclinic loop to a saddle at s ≈ 0.1339745962 (error estimate 5.9e-11, saddle at (x = 0.134, y = 0.5); the period passes 49.31 at s = 0.1339745962)", …],
 "cycle_ends": [{"kind": "homoclinic", "parameter_value": 0.1339745962, "error_estimate": 5.9e-11,
                 "last_parameter_value": 0.1339745962, "last_period": 49.31, "equilibria": [{"x": 0.1339745963, "y": 0.5}]}]}
```

The exact end is 1 − √(1 − 0.25) = 0.1339745962. At w = 0.95, beyond √3/2, the same call (no
initial state needed, 4 s) reports `"kind": "snic"` at s = 0.6525 = w² − 1/4, with the
saddle-node at (0.5, 0.95). The branch is followed with an adaptive collocation mesh and its end
is located by the cycle-end sweep on the line w = 0.5. (An earlier version followed the branch
on a fixed mesh; its period blew up in the wrong place, past the homoclinic end at s = 0.137,
and it reported spurious period doublings near the end.)

### 4.3 The CTRNN ring as a chart

> **You:** Now draw the (w, s) chart of the ring from section 3.

The assistant calls **`parameter_chart`** with the CTRNN model and `"parameters": ["w", "s"]`
(theta stays at 10, as the subtitle of the picture says). Result (trimmed):

```json
{"fixed_parameters": {"theta": 10.0},
 "curves": {"fold": 6, "hopf": 1},
 "codim2_points": [{"kind": "bautin", "w": -14.22, "s": 5.919},
                   {"kind": "bogdanov-takens", "w": -15.13, "s": 8.075},
                   {"kind": "cusp", "w": -15.14, "s": 8.083}],
 "cycle_ends": {"curve_count": 2, "point_count": 11, "points_by_kind": {"snic": 11},
   "runs": [{"curve": 1, "kind": "snic", "points": 6, "from": {"w": -15.41, "s": 8.397}, "to": {"w": -16.80967, "s": 10.0}},
            {"curve": 2, "kind": "snic", "points": 5, "from": {"w": -15.71, "s": 8.750}, "to": {"w": -16.80955, "s": 10.0}}]},
 "regions": [
   {"id": 1, "label": "1 cycle", "detail": "1 saddle", "point": {"w": -16.67, "s": 1.667}, "area_fraction": 0.3184},
   {"id": 2, "label": "1 stable eq", "detail": "", "point": {"w": -6.667, "s": 5.833}, "area_fraction": 0.6304},
   {"id": 4, "label": "4 stable eq", "detail": "3 saddles", "point": {"w": -15.0, "s": 9.583}, "area_fraction": 0.0368},
   {"id": 6, "label": "1 stable eq + 1 cycle", "detail": "", "point": {"w": -15.83, "s": 8.333}, "area_fraction": 0.008, "marked_by": "R6"},
   {"id": 7, "label": "4 stable eq", "detail": "9 saddles", "point": {"w": -16.67, "s": 10.0}, "area_fraction": 0.0016, "marked_by": "R7"},
   …],
 "notes": ["cycle-end sweep: following w: no cycle end on the line(s) s = 0.0, 0.5, …, 8.0: the cycle branches reach the edge of the followed parameter's range before their period blows up; …",
           "regions [3, 5, 7] are small (fewer than 3 grid points): …"]}
```

The picture: w runs across from −20 to 0, s up from 0 to 10. The grey Hopf curve climbs from
w ≈ −11.4 at s = 0 to the top edge near w = −17.6, with the Bautin point GH at (−14.2, 5.9),
the same point as in section 3.4. Left of the Hopf curve the ring oscillates ("1 cycle", a third
of the plane), right of it it rests ("1 stable eq", most of the rest). In the top-left corner the
black fold curves of the asymmetric equilibria (the three rotations of each coincide in this
plane, so six curves are drawn as two) form a wedge whose tip lies near (−13.4, 6.7); its left
arm passes through the Bogdanov–Takens point and the cusp, drawn together as "BT+CP" at
(−15.1, 8.1), and its right arm rises near w = −13. Inside the wedge the ring has "4 stable eq
(3 saddles)": the symmetric rest state plus three asymmetric ones, rotations of each other
around the ring. A green SNIC band runs along the left arm from (−15.4, 8.4) to the top edge at
(−16.8, 10). Small slivers next to the Hopf curve (R3, R6) have "1 stable eq + 1 cycle", the
bistability between rest and oscillation that section 3.4 predicted above the Bautin point, but
at this grid it is only a few cells wide. R5 ("1 stable eq") and R7 ("4 stable eq (9 saddles)",
a single cell at the top edge where the fold curves crowd together) are single grid points;
check them with `phase_portrait` before trusting them.

The SNIC run is reported as two curves 1e-4 apart (w = −16.80967 and −16.80955 at s = 10), one
per pair of nearly coinciding fold curves; the picture shows one band.

> **You:** And with the axes swapped?

With `"parameters": ["s", "w"]` the tool finds the same six fold curves, the same Hopf curve,
the same three codim-2 points and the same two SNIC runs: the fold and Hopf curves are seeded on
lines along both parameters, and the cycle ends come from sweeps following each, so the order of
the parameters only decides which axis is which. The regions have the same labels and areas;
only their ids differ. The bistable band is marked R2 and R5 there, and the id R2 sits at the
right edge of the chart, at the end of the band rather than in its middle.

### 4.4 Cost, and making it cheaper

With everything on, a chart is the most expensive call in the toolbox. On an idle machine with
6 threads, the single-loop chart took 186 s in a fresh process, most of it compilation and the
first cycle-end sweeps. The same call again took 89 s: 75 s for the two cycle-end sweeps, 13 s
for the 25 × 25 region census, and well under a second each for the fold/Hopf curves and the
drawing. The CTRNN chart took 163 s the first time and 56 s the second (44 s of it for the
sweeps), in either order of the parameters. Measured on the single loop, after compilation:

| Settings | Time |
|---|---|
| defaults | 84 s |
| `"regions": false` | 76 s |
| `"follow": "s"` (one cycle-end sweep) | 59 s |
| `"cycle_ends": false` | 14 s |
| `"cycle_ends": false, "grid": 15` | 5 s |
| `"cycle_ends": false, "regions": false` | 0.5 s |

To sketch a chart quickly, turn the cycle-end sweeps off and use a coarse grid; add the cycle
ends once the picture looks right. The grid-15 chart still found seven regions.

---

## 5. Tips

- **Pick the box deliberately.** It decides which equilibria exist, where continuation stops,
  and where `limit_cycle` starts integrating (by default, around its centre).
- **Start with `equilibria`.** The stability types tell you what to try next: folds and
  bistability → `equilibrium_branches`; unstable spirals → `limit_cycle`.
- **Missing branches or curves?** Raise `interior_grid` (`equilibrium_branches`: 3–5;
  `bifurcation_curves` and `parameter_chart` already use 3 interior lines in each direction).
  This seeds continuation from interior parameter values, which catches isolas and closed
  curves.
- **Jagged curves or skipped bifurcations?** Lower `max_step`.
- **The order of `parameters` does not matter** for `bifurcation_curves`, `cycle_end_curves`
  and `parameter_chart`: curves are seeded and swept along both parameters (section 4.3). If a
  SNIC lies on no fold curve found, `parameter_chart` says so; raise `interior_grid`.
- **Read the notes.** Small regions, failed stages, sweep lines without a cycle end (and why:
  no cycle, the edge of the range, stalling, turning back), SNIC extensions and trajectories
  leaving the box are all reported there.
- **`limit_cycle` only finds attracting cycles by forward integration.** To reach an
  unstable cycle, follow a stable cycle's branch with `parameter`, or give `period_guess` and
  an `initial_state` on the cycle. For slow oscillations, raise `integration_time`.
- **Errors are messages, not crashes.** A typo in an expression or an unknown parameter name
  comes back as an error the assistant can read and fix.
