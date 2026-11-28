# Theory

Derivations behind the code, in the order the problem is solved. Equation numbers are the
ones cited in source comments. References are listed at the end; everything here follows
openly published literature.

Contents: [1 Model](#1-vehicle-model) · [2 Optimal control problem](#2-the-optimal-control-problem-and-where-it-is-nonconvex) ·
[3 Lossless convexification](#3-the-3-dof-baseline-lossless-convexification) · [4 Convex constraints](#4-constraints-of-the-6-dof-problem) ·
[5 Linearization](#5-linearization) · [6 Discretization](#6-discretization) · [7 PTR](#7-the-penalized-trust-region-algorithm) ·
[8 TVLQR](#8-tracking-tvlqr-on-a-minimal-error-state) · [9 Truth model](#9-truth-model) · [10 Re-guidance](#10-receding-horizon-re-guidance)

---

## 1. Vehicle model

### 1.1 Frames and state

The inertial frame $I$ is fixed to the pad with $z$ up (flat, non-rotating Earth: the flight
lasts under 30 s and covers under 2 km). The body frame $B$ has its origin at the centre of
gravity and its $z$-axis along the vehicle's long axis, pointing from engine to nose.

```math
x = \begin{bmatrix} m & r_I^\top & v_I^\top & q^\top & \omega_B^\top \end{bmatrix}^\top \in \mathbb{R}^{14},
\qquad
u = \begin{bmatrix} T_B^\top & \tau \end{bmatrix}^\top \in \mathbb{R}^{4}
```

$T_B$ is the thrust vector in body axes, applied at the gimbal point $r_{T} = (0, 0, -l_T)$.
$\tau$ is a roll torque from cold-gas thrusters: a single gimballed engine produces no torque
about its own thrust line, so roll needs a separate actuator.

### 1.2 Attitude convention

$q = (q_0, q_1, q_2, q_3)$ is a scalar-first Hamilton quaternion with
$v_I = q \otimes v_B \otimes q^{*}$. The direction cosine matrix is

```math
C_{I\leftarrow B}(q) =
\begin{bmatrix}
1-2(q_2^2+q_3^2) & 2(q_1q_2-q_0q_3) & 2(q_1q_3+q_0q_2)\\
2(q_1q_2+q_0q_3) & 1-2(q_1^2+q_3^2) & 2(q_2q_3-q_0q_1)\\
2(q_1q_3-q_0q_2) & 2(q_2q_3+q_0q_1) & 1-2(q_1^2+q_2^2)
\end{bmatrix}
\tag{1.2}
```

and $C_{B\leftarrow I} = C_{I\leftarrow B}^\top$ is the matrix that Szmuk and Açıkmeşe [1]
write as a function of their "body-from-inertial" quaternion; it is the same parameterization.
Two consequences used repeatedly:

* the body $z$-axis in inertial coordinates is the third column of (1.2), so the tilt angle
  $\theta$ from vertical satisfies $\cos\theta = 1 - 2(q_1^2 + q_2^2)$;
* upright attitudes are exactly those with $q_1 = q_2 = 0$ (roll about the vertical is free).

### 1.3 Equations of motion

```math
\begin{aligned}
\dot m &= -\alpha \lVert T_B \rVert, \qquad \alpha = \frac{1}{I_{sp}\, g_0} &\text{(1.1)}\\
\dot r_I &= v_I &\text{(1.3)}\\
\dot v_I &= \frac{1}{m}\, C_{I\leftarrow B}(q)\,\bigl(T_B + F_a\bigr) + g_I &\text{(1.4)}\\
\dot q &= \tfrac12\, q \otimes \begin{bmatrix}0\\ \omega_B\end{bmatrix} = \tfrac12\,\Omega(\omega_B)\, q = \tfrac12\, \Xi(q)\,\omega_B &\\
J\dot\omega_B &= r_T \times T_B + r_{cp} \times F_a + \tau\, e_z - \omega_B \times J\omega_B &\text{(1.5)}
\end{aligned}
```

The aerodynamic force is the ellipsoidal still-air model used by Szmuk, Reynolds and
Açıkmeşe [2], with separate drag areas normal to and along the body axis:

```math
F_a = -\tfrac12\,\rho_0\, e^{-r_z/H}\, \lVert v_I\rVert\; D\; C_{B\leftarrow I}(q)\, v_I,
\qquad D = \mathrm{diag}(c_n, c_n, c_a)
\tag{1.6}
```

acting at a centre of pressure $r_{cp} = (0,0,l_{cp})$. With $c_n > c_a$ this produces lift as
well as drag: for a vehicle falling engine-first and tilted to steer, the normal force opposes
the lateral component of thrust, and because the centre of pressure lies above the centre of
gravity it also pitches the nose back toward the velocity vector.

The guidance model can be built with (1.6) (`aero_in_guidance=True`, the default flown
closed loop) or without it (the vacuum model of [1]). Wind, coefficient errors and the density
error are never known to guidance. Inertia is constant and the centre of gravity fixed, as in [1].

### 1.4 Vehicle parameters and their sources

The vehicle is a notional single-engine VTVL hopper in the class of SpaceX's Grasshopper.

| Parameter | Value | Source |
|---|---|---|
| Engine thrust (sea level) | 845 kN | Merlin 1D, public figure [9] |
| Specific impulse (sea level) | 282 s | Merlin 1D, public figure [9] |
| Throttle range | 40-100 % | Merlin 1D, publicly reported deep-throttle capability [9] |
| Body length, diameter | 32 m, 3.66 m | Grasshopper height [10]; Falcon 9 tank diameter (public figure) |
| Mass at start of landing phase | 46 t | assumed |
| Dry mass (structure + ballast + unusable propellant) | 38 t | assumed |
| Inertia (transverse, axial) | 3.0e6, 1.0e5 kg m² | assumed (slender cylinder of this mass and length) |
| CG above gimbal | 10 m | assumed |
| Gimbal limit, rate | 8°, 20°/s | assumed |
| Roll torque (RCS couple) | 10 kN m | assumed |
| Drag areas $c_a$, $c_n$ | 8, 25 m² | assumed: base area × 0.76; slender-body normal force $2\alpha$ × base area plus cross-flow |
| Centre of pressure above CG | 4 m | assumed (near the centroid of the side area) |

Mass properties of Grasshopper are not public. The masses are chosen so that the minimum
thrust is below the weight ($T_{min}/W = 0.75$ at 46 t), which the vehicle's publicly
demonstrated hover requires. Nothing here is real vehicle data beyond the cited engine and
geometry figures.

Guidance uses tightened limits so that the tracking controller keeps authority when the plan
rides a bound: throttle 45-90 % (hard guidance ceiling 96 %), gimbal 6°, roll torque 6 kN m.

---

## 2. The optimal control problem and where it is nonconvex

Minimum-fuel landing with free final time:

```math
\begin{aligned}
\min_{t_f,\,u(\cdot)}\quad & -m(t_f)\\
\text{s.t.}\quad & \dot x = f(x,u), \quad x(0) = x_0,\\
& r(t_f) = (0,0,h_g),\; v(t_f) = (0,0,-v_{td}),\; q_1(t_f)=q_2(t_f)=0,\; \omega(t_f)=0,\\
& T_B(t_f) = m(t_f)\,g\,e_z, \\
& \text{path constraints of section 4.}
\end{aligned}
```

The terminal condition is a trimmed descent at a low gate ($h_g$ = 2 m, $v_{td}$ = 1 m/s)
rather than rest on the ground. A fuel-optimal landing decelerates at about 8 m/s² until
the last instant, so an altitude error $e$ at the end turns into a touchdown speed
$\sqrt{v_{td}^2 + 2ae}$: 0.3 m of error is 2.4 m/s. Ending the optimal phase in an equilibrium
and flying the last two metres at constant sink rate removes that sensitivity (an altitude
error then only shifts the touchdown time) at a cost of about two seconds of hover propellant.
Requiring thrust = weight at the final node makes the hand-over to the hover regulator of
section 8 an equilibrium, so there is no thrust step.

Sources of nonconvexity:

1. **Dynamics.** Thrust enters (1.4) through $C(q)T_B/m$: bilinear in attitude and thrust,
   divided by a state. The quaternion kinematics are bilinear in $(q, \omega)$, Euler's
   equation is quadratic in $\omega$, the mass flow is the norm of the control, and (1.6) is
   nonlinear in $v$, $q$ and $r_z$.
2. **Free final time.** After time normalization the dynamics are multiplied by the unknown
   $t_f$.
3. **Thrust lower bound.** $\lVert T_B\rVert \ge T_{min}$ excludes a ball: the feasible
   control set is not convex.

Everything else (glide slope, tilt, rate, thrust upper bound, gimbal cone) is convex as
written in section 4. Section 3 removes item 3 exactly for the point-mass problem; sections
5-7 handle all three for the full problem by successive convexification.

---

## 3. The 3-DOF baseline: lossless convexification

### 3.1 Problem

Drop the rotational states and treat the thrust vector as the control:

```math
\dot r = v,\qquad \dot v = \frac{T}{m} + g,\qquad \dot m = -\alpha\lVert T\rVert,
\qquad 0 < \rho_1 \le \lVert T\rVert \le \rho_2,
\qquad \hat n^\top T \ge \lVert T\rVert\cos\theta_p .
```

### 3.2 Relaxation

Introduce a slack $\Gamma$ that bounds the thrust magnitude and takes its place in the mass
equation and in the bounds (Açıkmeşe and Ploen [3]):

```math
\lVert T\rVert \le \Gamma, \qquad \rho_1 \le \Gamma \le \rho_2, \qquad \dot m = -\alpha\Gamma,
\qquad \hat n^\top T \ge \Gamma\cos\theta_p .
\tag{3.4}
```

The control set in $(T,\Gamma)$ is now convex: a slice of a second-order cone. The relaxed
problem admits controls with $\lVert T\rVert < \Gamma$, which are not physical. The result of
[3], extended to the pointing constraint in [5], is that an optimal solution of the relaxed
problem never uses them: $\lVert T^\ast(t)\rVert = \Gamma^\ast(t)$ almost everywhere, so the
relaxation is lossless.

### 3.3 Why the relaxation is tight

Sketch of the argument of [3]. Let $\lambda_r, \lambda_v, \lambda_m$ be the costates of the
relaxed problem with $z = \ln m$ (below). The Hamiltonian is

```math
H = \lambda_r^\top v + \lambda_v^\top (u + g) - \alpha\lambda_m \sigma ,
```

and pointwise maximization over the control set $\{\lVert u\rVert \le \sigma,\ \sigma \in [\sigma_1,\sigma_2]\}$
gives, for any fixed $\sigma$, $u^\ast = \sigma\,\lambda_v/\lVert\lambda_v\rVert$ whenever
$\lambda_v \ne 0$: a linear function over a ball is maximized on its boundary. So the slack
constraint is active unless $\lambda_v(t) = 0$ on an interval. The costate dynamics are
$\dot\lambda_r = 0$, $\dot\lambda_v = -\lambda_r$, so $\lambda_v$ is affine in time; if it
vanished on an interval it would vanish identically together with $\lambda_r$, and the
transversality conditions would then force all costates to zero, contradicting the
non-triviality condition of the maximum principle. Hence $\lVert u^\ast\rVert = \sigma^\ast$
almost everywhere. Active state constraints (glide slope) and the pointing constraint
weaken the statement: tightness is then guaranteed only under additional conditions [4, 5].
This is why the code *measures* tightness on every solve instead of assuming it. The
measurement matters: "almost everywhere" allows isolated instants, and in the sampled problem
an instant is a node. In one of the reported solves a single node, the one at which the
pointing constraint leaves its bound, has $\lVert T\rVert$ several percent below $\Gamma$
(results, table 3). The optimal value of the relaxed problem is a lower bound on the original
problem either way.

### 3.4 Change of variables

With $\sigma = \Gamma/m$, $u = T/m$, $z = \ln m$ the dynamics become linear:

```math
\dot r = v,\qquad \dot v = u + g,\qquad \dot z = -\alpha\sigma, \qquad \lVert u\rVert\le\sigma .
```

The thrust bounds become $\rho_1 e^{-z} \le \sigma \le \rho_2 e^{-z}$. The left inequality is
convex but not a cone; the right one is concave. Expanding $e^{-z}$ about
$z_0(t) = \ln(m_0 - \alpha\rho_2 t)$, the log-mass under continuous maximum thrust, gives
conic and linear inner approximations [3]:

```math
\rho_1 e^{-z_0}\Bigl[1 - (z-z_0) + \tfrac12 (z-z_0)^2\Bigr] \;\le\; \sigma \;\le\; \rho_2 e^{-z_0}\bigl[1 - (z-z_0)\bigr]
\tag{3.7}
```

Since $z \ge z_0$, the left side over-estimates $\rho_1 e^{-z}$ and the right side
under-estimates $\rho_2 e^{-z}$ (alternating series, tangent of a convex function), so (3.7)
implies the true bounds: the approximation costs a little optimality, never feasibility.
At the final node, where the thrust is fixed to the weight (section 2), $\rho_1$ is the
engine's physical minimum rather than the tightened guidance value.

### 3.5 Discretization and final-time search

With $u$ and $\sigma$ piecewise linear in time (first-order hold) the linear dynamics
integrate exactly:

```math
\begin{aligned}
v_{k+1} &= v_k + \tfrac{\Delta t}{2}(u_k + u_{k+1}) + g\,\Delta t,\\
r_{k+1} &= r_k + \Delta t\, v_k + \Delta t^2\bigl(\tfrac13 u_k + \tfrac16 u_{k+1}\bigr) + \tfrac12 g\,\Delta t^2,\\
z_{k+1} &= z_k - \tfrac{\alpha\Delta t}{2}(\sigma_k + \sigma_{k+1}).
\end{aligned}
\tag{3.9}
```

For a fixed $t_f$ this is one SOCP. The optimal fuel is unimodal in $t_f$ on the feasible
interval [4], so the free final time is found by a coarse scan followed by golden-section
search (32 SOCPs).

### 3.6 Relation to the 6-DOF problem

In the 6-DOF problem the thrust direction can be at most (tilt limit + gimbal limit) from
vertical. The 3-DOF problem with $\theta_p = \theta_{max} + \delta_{max}$ and no rotational
dynamics is therefore a relaxation of the vacuum 6-DOF problem, and its fuel a lower bound.
Two consequences are used: the bound is reported next to every 6-DOF solution, and when the
3-DOF problem is infeasible the 6-DOF one is too, which is how the divert-envelope sweep
certifies infeasible initial conditions. The bound does not carry over to the model with
aerodynamics, where drag helps a descending vehicle brake.

---

## 4. Constraints of the 6-DOF problem

State constraints, imposed at nodes $k \ge 1$ (node 0 is the given initial state):

```math
\begin{aligned}
m &\ge m_{dry} &\text{(4.1)}\\
\lVert (r_x, r_y)\rVert &\le r_z / \tan\gamma_{gs} &\text{glide slope (4.2)}\\
\lVert (q_1, q_2)\rVert &\le \sqrt{(1-\cos\theta_{max})/2} &\text{tilt (4.3)}\\
\lVert \omega_B\rVert &\le \omega_{max} &\text{(4.4)}
\end{aligned}
```

(4.3) is the tilt bound $\cos\theta \ge \cos\theta_{max}$ rewritten with section 1.2; it is a
second-order cone in the quaternion, which is one reason for that attitude representation.

Control constraints at every node:

```math
\begin{aligned}
\lVert T_B\rVert &\le T_{max} &\text{(4.5)}\\
\cos\delta_{max}\,\lVert T_B\rVert &\le e_z^\top T_B &\text{gimbal cone (4.6)}\\
T_{min} &\le \lVert T_B\rVert \;\;\rightarrow\;\; T_{min} \le \frac{\bar T_B^\top}{\lVert \bar T_B\rVert}\, T_B &\text{(4.7)}\\
\lvert\tau\rvert &\le \tau_{max} &\text{(4.8)}
\end{aligned}
```

(4.7) is the only nonconvex constraint. It is linearized about the previous iterate
$\bar T_B$; the linearization is a half-space tangent to the excluded ball, hence an *inner*
approximation: any $T_B$ that satisfies it satisfies the original constraint (Cauchy-Schwarz).
It is not imposed at the final node, where the thrust equals the weight: with $m \ge m_{dry}$
that is above the engine's physical minimum, and applying the tightened guidance floor there
would make the last 775 kg of propellant unusable (the weight at 38.8 t equals the floor).

With first-order-hold controls, convex control constraints imposed at the nodes hold in
between. State constraints and (4.7) are only guaranteed at the nodes.

---

## 5. Linearization

The dynamics are linearized about a reference $(\bar x, \bar u)$:
$A = \partial f/\partial x$, $B = \partial f/\partial u$. All blocks are derived by hand and
checked against complex-step differentiation to round-off (`tests/test_dynamics.py`). Write
$R = C_{I\leftarrow B}(q)$ and $F = T_B + F_a$.

```math
\begin{aligned}
\frac{\partial \dot m}{\partial T_B} &= -\alpha\,\frac{T_B^\top}{\lVert T_B\rVert} &\text{(5.2)}\\[2pt]
\frac{\partial \dot v}{\partial m} &= -\frac{R F}{m^2}, \qquad
\frac{\partial \dot v}{\partial T_B} = \frac{R}{m} &\text{(5.3)}\\[2pt]
\frac{\partial \dot v}{\partial q} &= \frac1m\Bigl[G(q, F) + R\,\frac{\partial F_a}{\partial q}\Bigr],
\qquad G(q,w) = \frac{\partial\,(R(q)\,w)}{\partial q}\in\mathbb{R}^{3\times4} &\text{(5.4)}\\[2pt]
\frac{\partial \dot q}{\partial q} &= \tfrac12\,\Omega(\omega), \qquad
\frac{\partial \dot q}{\partial \omega} = \tfrac12\,\Xi(q) &\text{(5.5)}\\[2pt]
\frac{\partial \dot\omega}{\partial \omega} &= -J^{-1}\bigl([\omega]_\times J - [J\omega]_\times\bigr) &\text{(5.6)}\\[2pt]
\frac{\partial \dot\omega}{\partial T_B} &= J^{-1}[r_T]_\times, \qquad
\frac{\partial \dot\omega}{\partial \tau} = J^{-1} e_z &\text{(5.7)}
\end{aligned}
```

$G(q,w)$ is obtained by differentiating (1.2) entry by entry (it is written out in
`dynamics._rot_jac`). Because (1.2) is used as written, without normalizing $q$, the Jacobian
is exact also off the unit sphere, where intermediate SCvx iterates live.

For the aerodynamic force (1.6), with $v_B = R^\top v$, $s = \lVert v\rVert$ and
$k = \tfrac12\rho_0 e^{-r_z/H}$:

```math
\begin{aligned}
\frac{\partial F_a}{\partial v} &= -k\Bigl[(D v_B)\,\frac{v^\top}{s} + s\,D R^\top\Bigr] &\text{(5.8)}\\[2pt]
\frac{\partial F_a}{\partial q} &= -k\,s\,D\,\frac{\partial (R^\top v)}{\partial q}, \qquad
\frac{\partial F_a}{\partial r_z} = -\frac{F_a}{H} &\text{(5.9)}\\[2pt]
\frac{\partial \dot v}{\partial (\cdot)} &\mathrel{+}= \frac{R}{m}\frac{\partial F_a}{\partial (\cdot)}, \qquad
\frac{\partial \dot\omega}{\partial (\cdot)} \mathrel{+}= J^{-1}[r_{cp}]_\times \frac{\partial F_a}{\partial (\cdot)} &\text{(5.10)}
\end{aligned}
```

$R^\top$ is $R$ with $q_0 \to -q_0$, so $\partial(R^\top v)/\partial q$ reuses $G$ with the
first column negated. $s$ is regularized as $\sqrt{v^\top v + \epsilon^2}$ to stay
differentiable at rest.

---

## 6. Discretization

### 6.1 Time dilation

Normalize time to $\tau\in[0,1]$ with $t = \sigma\tau$; the final time $\sigma$ becomes a
decision variable and $x' = \mathrm{d}x/\mathrm{d}\tau = \sigma f(x,u)$. Linearizing about
$(\bar x, \bar u, \bar\sigma)$:

```math
x' \approx \bar\sigma A(\tau)\,x + \bar\sigma B(\tau)\,u + f(\bar x,\bar u)\,\sigma + z(\tau),
\qquad z = -\bar\sigma\,(A\bar x + B\bar u).
```

### 6.2 First-order hold and exact discretization

Controls are piecewise linear between $K$ nodes:
$u(\tau) = \lambda^-(\tau)u_k + \lambda^+(\tau)u_{k+1}$, with
$\lambda^- = (\tau_{k+1}-\tau)/\Delta\tau$, $\lambda^+ = 1-\lambda^-$. The solution of the
linear time-varying system over one interval is

```math
x_{k+1} = A_k x_k + B_k^- u_k + B_k^+ u_{k+1} + \Sigma_k\,\sigma + z_k ,
```

where, with $\Phi(\tau,\xi)$ the state transition matrix of $x' = \bar\sigma A x$,

```math
A_k = \Phi(\tau_{k+1},\tau_k),\quad
B_k^\pm = \int_{\tau_k}^{\tau_{k+1}}\!\!\Phi(\tau_{k+1},\xi)\,\bar\sigma B(\xi)\,\lambda^\pm(\xi)\,\mathrm{d}\xi,\quad
\Sigma_k = \int_{\tau_k}^{\tau_{k+1}}\!\!\Phi(\tau_{k+1},\xi)\,f(\xi)\,\mathrm{d}\xi .
```

The usual implementation integrates $\Phi(\xi,\tau_k)$ and the integrands
$\Phi^{-1}B\lambda^\pm$, which needs a matrix inverse at every integrator stage. Differentiating
the integrals with respect to their upper limit gives the same quantities as the solution of
one matrix ODE with no inverse:

```math
M' = \bar\sigma A\,M + \begin{bmatrix} 0 & \bar\sigma B\lambda^- & \bar\sigma B\lambda^+ & f\end{bmatrix},
\qquad M = \begin{bmatrix}\Phi & B^- & B^+ & \Sigma\end{bmatrix},\quad M(\tau_k) = \begin{bmatrix} I & 0 & 0 & 0\end{bmatrix}
\tag{6.6}
```

(6.6) is integrated together with the nonlinear state, started at the reference node
$\bar x_k$ on every interval (multiple shooting), with RK4 and 10 steps per interval, all
intervals in one batched sweep. Because the linearization is taken about the *propagated*
trajectory $\tilde x(\tau)$,

```math
z_k = \tilde x_{k+1} - A_k\bar x_k - B_k^-\bar u_k - B_k^+\bar u_{k+1} - \Sigma_k\bar\sigma ,
```

and the same sweep yields the **defect** $\bar x_{k+1} - \tilde x_{k+1}$: how far the
reference is from satisfying the nonlinear dynamics. "Exact" means exact for the linear
time-varying model with first-order-hold inputs; the only numerical error is that of the
integrator (below 1e-6 in scaled units, `tests/test_discretize.py`).

### 6.3 Verification

After convergence the controls are replayed open loop, in a single shot from the first node
over the whole trajectory, through the nonlinear dynamics with an adaptive eighth-order
integrator (DOP853, relative tolerance 1e-11). The difference to the node states is the
honest measure of dynamic feasibility; it is reported per scenario in `docs/results.md`.
The quaternion norm is not constrained in the subproblem: the kinematics preserve it, so the
converged nodes are unit to about 1e-7.

---

## 7. The penalized trust region algorithm

### 7.1 Subproblem

PTR (Reynolds et al. as presented in Malyuta et al. [6]; see also SCvx [7]) solves, at each
iteration, the convex problem obtained from sections 4-6 about the previous iterate
$(\bar x, \bar u, \bar\sigma)$, in scaled variables $\hat x, \hat u, \hat\sigma$:

```math
\begin{aligned}
\min\quad & -\hat m_K
\;+\; \underbrace{\tfrac{1}{K}\textstyle\sum_k \bigl(w_g \lVert \hat T_{xy,k}\rVert^2 + w_\tau\lvert\hat\tau_k\rvert\bigr)}_{\text{regularization, 7.4}}
\;+\; \underbrace{w_{vc}\bigl(\textstyle\sum_k\lVert\nu_k\rVert_1 + \sum_k \nu^s_k\bigr)}_{\text{virtual control and buffer}}\\
& +\; \underbrace{w_s\textstyle\sum_k \mathbf{1}^\top s_k + w_T \sum_k o_k}_{\text{soft margins, 7.5}}
\;+\; \underbrace{w_{tr}\Bigl(\textstyle\sum_k \lVert\hat x_k-\bar{\hat x}_k\rVert^2 + \lVert\hat u_k-\bar{\hat u}_k\rVert^2 + (\hat\sigma-\bar{\hat\sigma})^2\Bigr)}_{\text{trust region}}\\[4pt]
\text{s.t.}\quad & \hat x_{k+1} = \hat A_k\hat x_k + \hat B_k^-\hat u_k + \hat B_k^+\hat u_{k+1} + \hat\Sigma_k\hat\sigma + \hat z_k + \nu_k,\\
& \hat x_0 = \hat x_{init},\quad \text{terminal conditions},\quad \text{(4.1)-(4.8)},\quad
T_{min} - \bar b_k^\top T_k \le \nu^s_k,\quad \lvert\hat\sigma-\bar{\hat\sigma}\rvert \le \kappa\,\bar{\hat\sigma}.
\end{aligned}
```

* **Virtual control** $\nu_k$ makes the linearized dynamics always feasible: the first
  linearization, about a guess that is not a trajectory, could otherwise have an empty
  feasible set (artificial infeasibility). Its 1-norm penalty is *exact*: for $w_{vc}$ larger
  than the dual variables of the dynamics, a solution with $\nu = 0$ exists whenever the
  original problem is feasible, and the solver then returns it. $\nu^s$ plays the same role
  for the linearized constraint (4.7).
* **Trust region.** The linearization is only valid near the reference. PTR keeps the step
  small with a penalty rather than a hard bound; the weight is fixed, there is no ratio test.
  The quadratic form is used because a 2-norm penalty would stop the iteration wherever the
  cost gradient is smaller than the weight.
* The subproblem is a second-order cone program with a quadratic objective. It is built once
  with cvxpy as a DPP problem: the matrices, the reference and the initial state are
  parameters, so each iteration only updates values and calls Clarabel.

### 7.2 Scaling

Scaling is done in two layers.

*Units.* One unit each of length (1000 m), time (10 s) and mass (46 t) nondimensionalizes the
whole model (`params.Units`). Gravity becomes 0.98, velocities are in units of 100 m/s,
thrust in units of 460 kN: position, velocity, mass and thrust are all O(1). The transverse
inertia becomes 6.5e-5 and the lever arm 0.01, but only their ratio enters the dynamics.

*Variables.* What is left is scaled by bounds: $x = S_x\hat x$, $u = S_u\hat u$, with body
rate scaled by $\omega_{max}$, thrust by $T_{max}$, roll torque by $\tau_{max}$ and the
time dilation by 20 s. The roll torque is the entry that needs it: 6 kN m is 1.3e-5 in the
unit system, five orders of magnitude below the thrust. The discrete matrices are
transformed consistently, $\hat A = S_x^{-1}AS_x$, $\hat B = S_x^{-1}BS_u$,
$\hat\Sigma = S_x^{-1}\Sigma S_\sigma$.

Scaling determines what the trust region, the virtual-control norm and the stopping test
*mean*: all three are sums over unlike quantities. With every scaled variable O(1) over its
range, one trust-region weight and one tolerance treat a metre of position and 0.03°/s of
body rate comparably, and the penalty weights are meaningful relative to the cost
(1 unit = the full initial mass).

### 7.3 Convergence criteria

The iteration stops when both hold:

```math
\textstyle\sum_k\lVert\nu_k\rVert_1 + \sum_k\nu^s_k \le \epsilon_{vc} = 10^{-6},
\qquad
\max\Bigl(\max_k\lVert\hat x_k - \bar{\hat x}_k\rVert_\infty,\; \lvert\hat\sigma-\bar{\hat\sigma}\rvert\Bigr) \le \epsilon_{tr} = 2\times10^{-3}.
```

The first says the solution satisfies the *linearized* dynamics without help. The second says
the iterate is, to tolerance, a fixed point of the linearize-solve map, i.e. a stationary point
of the penalized nonconvex problem [6, 7]; a small step also means a small linearization
error (it is second order in the step), so the *nonlinear* defect is small, which section 6.3
checks independently. In physical units the step tolerance is 2 m, 0.2 m/s, 0.2° and 0.03°/s.
A re-plan that does not meet both tests within its iteration budget is discarded.

SCvx converges to a local stationary point, not a global optimum, and the result can depend on
the initial guess; `docs/results.md` compares cold and warm starts.

### 7.4 Regularization of flat directions

Fuel depends on the thrust *magnitude* profile. The gimbal history and the roll channel affect
it only through second-order effects, so the fuel-only problem has directions in which the
cost is nearly flat. Two things go wrong there: the optimizer returns bang-bang gimbal chatter
from node to node (useless as a feedforward), and a proximal method takes steps proportional to
(gradient / $w_{tr}$), so it crawls along those directions and never meets a step tolerance.

Two small terms remove the degeneracy: $w_g = 1$ on the mean squared lateral thrust fraction,
and $w_\tau = 0.1$ on mean $\lvert\tau/\tau_{max}\rvert$ (which also stands in for cold-gas
consumption). Their cost in propellant is measured against an unregularized run and
reported (results, table 4).

Some flatness remains, in the translational path of large diverts: solutions reached from
different initial guesses agree in fuel to about a kilogram but can differ by metres in
position at some nodes (tables 4 and 5). The fuel is a property of the problem; the trajectory
is, to that extent, a property of the starting point.

### 7.5 Soft guidance margins and the time-dilation bound

Guidance limits are margins, not physical limits. When a plan rides one of them, a re-plan
started from a slightly worse state has an empty feasible set, and the violation ends up in the
virtual control, which wrecks the solve. Two cases occur in flight:

* The plan rides the tilt cone and the tracked vehicle overshoots it. The cone constraints
  (4.2)-(4.4) therefore carry a nonnegative slack $s_k$, normalized by the bound, with an
  exact penalty $w_s$.
* A fuel-optimal plan ends on a maximum-thrust arc; from a state that is slightly low or fast
  no plan within $T_{max}$ exists. The preferred bound (90 %) may therefore be exceeded by
  $o_k \ge 0$ up to a hard ceiling (96 %), with an exact penalty $w_T$.

Both slacks are zero in every cold-start solution (reported). The hard actuator limits stay
outside what guidance may plan with.

The time dilation gets a hard step bound $\lvert\Delta\sigma\rvert\le 0.15\,\bar\sigma$ in
addition to the penalty. Constraints are checked at nodes, and the node *times* move with
$\sigma$, so a strong penalty gradient (slack, virtual control) can otherwise be reduced by
moving the nodes instead of changing the trajectory; during development, with only the weak
quadratic penalty, this produced jumps of several seconds in $t_f$ and convergence to much
worse local solutions.

---

## 8. Tracking: TVLQR on a minimal error state

### 8.1 Why not the 14-state linearization

The $(A,B)$ of section 5 treat the four quaternion components as independent. A unit
quaternion has three degrees of freedom: perturbations along $q$ itself change its norm, not
the attitude. In the 14-state linearization that direction is a state the controls cannot
influence in any meaningful way and that the real system never excites; an LQR designed on it
spends weight on a fictitious error, the weighting matrix on the quaternion block is not a
weight on attitude error, and the Riccati solution inherits an uncontrollable mode. The same
holds for mass, which thrust can only decrease.

### 8.2 Error state

Define the 12-dimensional error

```math
\xi = \begin{bmatrix}\delta r\\ \delta v\\ \delta\theta\\ \delta\omega\end{bmatrix},
\qquad q = \bar q \otimes \exp(\delta\theta),
```

with $\delta\theta$ the body-frame rotation vector from the reference attitude to the actual
one (`quat.error_rotvec`). To first order

```math
q - \bar q \approx \bar q\otimes\begin{bmatrix}0\\ \tfrac12\delta\theta\end{bmatrix} = \tfrac12\,\Xi(\bar q)\,\delta\theta ,
\qquad \Xi(q)^\top\Xi(q) = I_3,\quad \Xi(q)^\top q = 0 .
\tag{8.2}
```

The columns of $\Xi(\bar q)$ span the tangent space of the unit sphere at $\bar q$: (8.2) maps
the attitude error into exactly the three physical directions and nothing along $\bar q$.
This gives the maps between the error and a state perturbation $\delta x \in \mathbb{R}^{14}$:

```math
\delta x = E(\bar q)\,\xi,\qquad \xi = E^{+}(\bar q)\,\delta x,
\qquad
E = \begin{bmatrix} 0_{1\times 12}\\ \mathrm{blkdiag}(I_6,\ \tfrac12\Xi(\bar q),\ I_3)\end{bmatrix},\quad
E^{+} = \begin{bmatrix} 0_{12\times 1} & \mathrm{blkdiag}(I_6,\ 2\,\Xi(\bar q)^\top,\ I_3)\end{bmatrix}
\tag{8.4}
```

with $E^{+}E = I_{12}$. The mass row is zero: mass error is not regulated. Instead the
feedforward thrust is rescaled by (estimated mass / reference mass), i.e. the plan is tracked
as an acceleration profile.

### 8.3 Discrete error dynamics and Riccati recursion

The reference is propagated between guidance nodes on a grid of step $h \le 20$ ms (the
control period). On each step the continuous Jacobians are evaluated at the midpoint and
discretized with a zero-order hold,
$A_d = I + hA + \tfrac12 h^2A^2$, $B_d = h(I + \tfrac12 hA)B$, then projected with the error
maps at the two ends of the step:

```math
\xi_{i+1} = \underbrace{E^{+}(\bar q_{i+1})\,A_{d,i}\,E(\bar q_i)}_{A_{\xi,i}}\;\xi_i
          + \underbrace{E^{+}(\bar q_{i+1})\,B_{d,i}}_{B_{\xi,i}}\;\delta u_i
\tag{8.6}
```

Using $E$ at step $i$ and $E^{+}$ at step $i+1$ accounts for the rotation of the tangent
space along the trajectory without an explicit $\dot E$ term. (8.6) is checked against finite
differences through the nonlinear dynamics, perturbing with $q\otimes\exp(\delta\theta)$
(`tests/test_closedloop.py`).

The gains follow from the backward recursion, in Joseph form:

```math
K_i = (R + B_\xi^\top P_{i+1}B_\xi)^{-1}B_\xi^\top P_{i+1}A_\xi,\qquad
P_i = Q + K_i^\top R K_i + (A_\xi - B_\xi K_i)^\top P_{i+1}(A_\xi - B_\xi K_i)
\tag{8.8}
```

with $Q$, $R$ from Bryson's rule (1 m, 1 m/s, 2°, 3°/s; 20 kN lateral and 40 kN axial thrust,
2 kN m roll torque) in nondimensional units. The terminal cost $P_N$ is the infinite-horizon
cost-to-go of the hover regulator at the landed mass (fixed point of the same recursion). The
time-varying gains therefore converge to the hover gain as the plan ends, and the terminal
descent, which is flown with that gain about a reference sinking at $v_{td}$, starts without
a gain discontinuity. The control law is

```math
u = \begin{bmatrix}\tfrac{\hat m}{\bar m}\,\bar T_B\\ \bar\tau\end{bmatrix} - K_i\,\xi .
```

### 8.4 Saturation and authority limits

* **Actuator envelope.** The command is clipped to the gimbal cone first (direction, i.e.
  attitude control, has priority) and to the throttle range second; the plant enforces the
  same limits independently, plus rate limits and lag the controller does not model.
* **Bounded position-loop authority.** A position error is corrected by tilting. With the
  weights above the regulator trades about 2° of tilt per metre of position error, so an
  unbounded error would command an unbounded attitude excursion beyond the tilt limit the plan
  was built for. The translational error fed back is therefore clamped (3 m, 3 m/s). Inside
  the clamp the loop is the LQR; beyond it the tracker holds a bounded attitude offset and
  the remaining trajectory error is left to the next re-plan. This is the division of labour
  between the two loops, and it is why the one-shot baseline (same tracker, no re-plan)
  cannot recover from large model error.
* There is no integral action: steady disturbances (misalignment, CG offset, thrust scale)
  leave steady offsets, which the terminal descent tolerates by construction.

The LQR does not model engine lag (0.1-0.2 s), the gimbal servo or its rate limit. The weights
were chosen with that in mind: during development a set with twice the position gain showed
a gimbal rate-limit oscillation in Monte Carlo and was rejected. That is an observation, not a
margin analysis, and it is not part of the reported results.

---

## 9. Truth model

The plant (`truth.py`) integrates the rigid-body equations with fixed-step RK4 at 200 Hz; the
controller runs at 50 Hz. It differs from the guidance model in the following ways.

| Effect | Model | Known to guidance |
|---|---|---|
| Aerodynamic force and moment | (1.6) on the air-relative velocity, at the centre of pressure | nominal coefficients only (or not at all for the vacuum model) |
| Atmosphere | exponential density, dispersed sea-level value | nominal |
| Wind | steady horizontal wind + first-order Gauss-Markov gusts (time constant 3 s) | no |
| Engine | first-order thrust lag, throttle limits 40-100 %, thrust scale error | no (limits tightened) |
| Gimbal | first-order servo, 20°/s rate limit, 8° cone | no (cone tightened) |
| Thrust misalignment | fixed angular offset of the thrust line | no |
| Mass properties | dispersed Isp, mass, principal inertias, CG offset (lateral and axial) | estimated mass only |
| Navigation | estimate = truth + bias + white noise; position bias grows with altitude | n/a |

The navigation model is an **error model, not a filter**: there is no sensor simulation and no
estimator dynamics. Its 1σ levels are 0.15 m + 0.2 % of altitude in position, 0.05 m/s,
0.1°, 0.01°/s and 0.5 % in mass, with white noise on top.

Touchdown is detected when the altitude of the reference point reaches zero; the state is
interpolated linearly to the crossing.

---

## 10. Receding-horizon re-guidance

Every 2 s, while at least 4 s remain, guidance re-solves the problem to the same terminal
condition (a shrinking horizon: the node count is fixed, the free final time is re-optimized).

```text
t_s                 sample the navigation estimate; start solving
                    initial state for the solve  = state PREDICTED for t_s + d
                    initial guess                = remainder of the active plan, resampled
t_s + d             the new plan and its TVLQR gains become active
```

* **Computation delay.** A plan computed from the state at $t_s$ is not available at $t_s$.
  The solve therefore starts from the state predicted for $t_s + d$, obtained by propagating
  the guidance model under the *tracking law* (feedforward + feedback) over the delay; using
  the feedforward alone ignores that the controller is pulling the vehicle toward the plan.
* **Budget, not stopwatch.** $d$ is a fixed budget of 1.0 s rather than the measured solve
  time, so that a run is a deterministic function of its seed. Every solve's measured wall
  time (SCvx + TVLQR synthesis) is logged; the results report the distribution and the number
  of solves that exceeded the budget.
* **Fallback.** A re-plan that has not converged within 12 iterations is discarded and the
  vehicle keeps flying the previous plan and gains.

---

## References

1. M. Szmuk and B. Açıkmeşe, "Successive Convexification for 6-DoF Mars Rocket Powered Landing
   with Free-Final-Time," AIAA GNC 2018. arXiv:1802.03827.
2. M. Szmuk, T. P. Reynolds and B. Açıkmeşe, "Successive Convexification for Real-Time 6-DoF
   Powered Descent Guidance with State-Triggered Constraints," JGCD 2020. arXiv:1811.10803.
3. B. Açıkmeşe and S. R. Ploen, "Convex Programming Approach to Powered Descent Guidance for
   Mars Landing," JGCD 30(5), 2007.
4. L. Blackmore, B. Açıkmeşe and D. P. Scharf, "Minimum-Landing-Error Powered-Descent Guidance
   for Mars Landing Using Convex Optimization," JGCD 33(4), 2010.
5. B. Açıkmeşe, J. M. Carson III and L. Blackmore, "Lossless Convexification of Nonconvex
   Control Bound and Pointing Constraints of the Soft Landing Optimal Control Problem,"
   IEEE TCST 21(6), 2013.
6. D. Malyuta, T. P. Reynolds, M. Szmuk, T. Lew, R. Bonalli, M. Pavone and B. Açıkmeşe,
   "Convex Optimization for Trajectory Generation," IEEE Control Systems Magazine 42(5), 2022.
   arXiv:2106.09125.
7. Y. Mao, M. Szmuk and B. Açıkmeşe, "Successive Convexification: A Superlinearly Convergent
   Algorithm for Non-convex Optimal Control Problems," arXiv:1804.06539.
8. P. J. Goulart and Y. Chen, "Clarabel: An interior-point solver for conic programs with
   quadratic objectives," arXiv:2405.12762.
9. Merlin 1D sea-level thrust, specific impulse and throttle range as publicly reported;
   summarized at https://en.wikipedia.org/wiki/SpaceX_Merlin (retrieved November 2026).
10. Grasshopper test vehicle height and flight history as publicly reported; summarized at
    https://en.wikipedia.org/wiki/SpaceX_reusable_launch_system_development_program (retrieved
    November 2026).
