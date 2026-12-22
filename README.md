# Parallelogram Determinant Robot: MuJoCo 6-DOF Engraver

6-DOF parallelogram robot arm simulation in MuJoCo with determinant visualization, inverse kinematics, and draw/PNG engraving.

> **Status:** work in progress. This document describes the mathematical model implemented in the code.

---




https://github.com/user-attachments/assets/dbb065d8-59f9-4d91-9b2e-60b8447148c1


## 1. Matrix as a Parallelogram

A $`2\times 2`$ matrix is read column-wise as two vectors:

```math
M=\begin{bmatrix} a & b\\ c & d\end{bmatrix},\qquad
\mathbf v_1=\begin{bmatrix}a\\ c\end{bmatrix},\qquad
\mathbf v_2=\begin{bmatrix}b\\ d\end{bmatrix}
```

The parallelogram has vertices $`O,\ \mathbf v_1,\ \mathbf v_1+\mathbf v_2,\ \mathbf v_2`$.

```math
\det M = ad-bc,\qquad \text{Area}=\lvert\det M\rvert
```

| $`\det M`$ | Orientation | Meaning |
|---|---|---|
| $`>0`$ | counter-clockwise | $`\mathbf v_2`$ lies to the left of $`\mathbf v_1`$ |
| $`<0`$ | clockwise | $`\mathbf v_2`$ lies to the right of $`\mathbf v_1`$ |
| $`=0`$ | degenerate | $`\mathbf v_1 \parallel \mathbf v_2`$, the parallelogram collapses to a line |

---

## 2. Link Geometry and Constants

The arm lies in a vertical plane (radial axis $`r`$, height $`z`$). The plane rotates about the world $`z`$-axis by the base angle $`\theta_1`$.

| Symbol | Value | Meaning |
|---|---|---|
| $`s`$ | $`0.15`$ m | scale from matrix units to meters |
| $`d_1`$ | $`0.55`$ m | height of joint $`J_2`$ |
| $`a_1`$ | $`0.25`$ m | radial offset of joint $`J_2`$ |
| $`a_3`$ | $`0.18`$ m | elbow offset |
| $`d_4`$ | $`0.65`$ m | forearm length |
| $`d_6`$ | $`0.15`$ m | wrist length |
| $`\ell_{tmac}`$ | $`0.08`$ m | flange to Tmac |
| $`\ell_{tool}`$ | $`0.17`$ m | Tmac to tool tip |

```math
L_1=3s,\qquad L_2=4s,\qquad L_3=\sqrt{a_3^2+d_4^2},\qquad \varphi=\operatorname{atan2}(a_3,d_4)
```

```math
\ell_{off}=d_6+\ell_{tmac}=0.23\ \text{m}
```

---

## 3. Matrix to Joint Positions

With $`J_2=(a_1,\ d_1)`$ in the $`(r,z)`$ plane, the matrix columns are mapped with a mirrored $`r`$ direction so that Link 2' points backward:

```math
J_2'=J_2+s\begin{bmatrix}-a\\ c\end{bmatrix},\qquad
J_3=J_2+s\begin{bmatrix}-b\\ d\end{bmatrix},\qquad
J_3'=J_2+s\begin{bmatrix}-(a+b)\\ c+d\end{bmatrix}
```

The mirroring is a reflection of one axis applied to the whole figure, so the area stays $`\lvert\det M\rvert`$.

Joint labels in the plots use matrix coordinates, with $`J_2`$ as the origin:

```math
(x_m,\ y_m)=\left(\frac{a_1-p_r}{s},\ \frac{p_z-d_1}{s}\right)
```

So $`J_2=(0,0)`$, $`J_2'=(a,c)`$, $`J_3=(b,d)`$ and $`J_3'=(a+b,\ c+d)`$.

---

## 4. Forward Kinematics

Forearm direction and its normal in the arm plane:

```math
\mathbf f=\begin{bmatrix}\cos\theta_3\\ 0\\ \sin\theta_3\end{bmatrix},\qquad
\mathbf n=\begin{bmatrix}-\sin\theta_3\\ 0\\ \cos\theta_3\end{bmatrix}
```

```math
J_4=J_3+a_3\,\mathbf n,\qquad J_5=J_4+d_4\,\mathbf f
```

Rotations use Rodrigues' formula for a unit axis $`\mathbf k`$:

```math
\mathcal R(\mathbf v,\mathbf k,\alpha)=\mathbf v\cos\alpha+(\mathbf k\times\mathbf v)\sin\alpha+\mathbf k(\mathbf k\cdot\mathbf v)(1-\cos\alpha)
```

Wrist axes:

```math
\mathbf b=\mathcal R(\hat{\mathbf y},\mathbf f,\theta_4),\qquad
\mathbf f_6=\mathcal R(\mathbf f,\mathbf b,\theta_5)
```

```math
J_6=J_5+d_6\,\mathbf f_6,\qquad
T_{mac}=J_6+\ell_{tmac}\,\mathbf f_6
```

Tool axis:

```math
\mathbf u=\mathcal R\Big(\mathcal R\big(\mathcal R(-\mathbf n,\mathbf f,\theta_4),\mathbf b,\theta_5\big),\mathbf f_6,\theta_6\Big),\qquad
P_{tip}=T_{mac}+\ell_{tool}\,\mathbf u
```

Finally, every point is rotated by the base angle:

```math
\mathbf p_{world}=R_z(\theta_1)\,\mathbf p
```

---

## 5. Inverse Kinematics

The target is the tool tip $`P=(x,y,z)`$ in world coordinates. The arm is reduced to a planar two-link problem. The first link is $`\mathbf v_2`$ with length $`L_2`$. The second link goes from $`J_3`$ to the wrist point $`J_5`$ with length $`L_3`$ (it contains both $`a_3`$ and $`d_4`$).

### 5.1 Tool orientation and wrist point

**Flat plane (tool pointing down):**

```math
\theta_1=\operatorname{atan2}(y,x),\qquad
r_w=\sqrt{x^2+y^2}-\ell_{off},\qquad
z_w=z+\ell_{tool}
```

```math
\theta_5=\theta_3,\qquad \theta_6=0,\qquad \theta_4=0
```

**Vertical plane (tool horizontal, facing the board):**

```math
\theta_1=\operatorname{atan2}(y,\ x-\ell_{tool}),\qquad
r_w=\sqrt{(x-\ell_{tool})^2+y^2},\qquad
z_w=z+\ell_{off}
```

```math
\theta_5=\theta_3+\frac{\pi}{2},\qquad \theta_6=\operatorname{wrap}(\pi+\theta_1),\qquad \theta_4=0
```

where $`\operatorname{wrap}(\alpha)=(\alpha+\pi)\bmod 2\pi-\pi`$.

### 5.2 Planar two-link solution

Wrist point relative to $`J_2`$:

```math
p_x=r_w-a_1,\qquad p_z=z_w-d_1,\qquad D=\sqrt{p_x^2+p_z^2}
```

The target is reachable only if

```math
\lvert L_2-L_3\rvert<D<L_2+L_3
```

Law of cosines (elbow-up branch):

```math
\alpha=\arccos\frac{L_2^2+D^2-L_3^2}{2L_2D},\qquad
\theta_2=\operatorname{atan2}(p_z,p_x)+\alpha
```

```math
\mathbf v_2=L_2\begin{bmatrix}\cos\theta_2\\ \sin\theta_2\end{bmatrix}
```

The forearm direction (from $`J_3`$ to $`J_5`$) is

```math
\psi=\operatorname{atan2}(p_z-v_{2z},\ p_x-v_{2x}),\qquad
\theta_3=\operatorname{wrap}(\psi-\varphi)
```

because $`a_3\mathbf n+d_4\mathbf f`$ makes the fixed angle $`\varphi`$ with $`\mathbf f`$.

### 5.3 Joint limits

```math
\lvert\theta_1\rvert\le180^\circ,\quad \lvert\theta_3\rvert\le100^\circ,\quad \lvert\theta_4\rvert\le180^\circ,\quad \lvert\theta_5\rvert\le120^\circ,\quad \lvert\theta_6\rvert\le180^\circ
```

If a target violates reachability or a limit, the point is skipped and the board border turns red.

---

## 6. Recovering the Matrix from IK

In IK mode $`\mathbf v_1`$ is kept parallel to the forearm, with length $`L_1`$, which is what the parallelogram linkage does physically:

```math
\mathbf v_1=-L_1\begin{bmatrix}\cos\theta_3\\ \sin\theta_3\end{bmatrix}
```

Converting back to matrix entries:

```math
a=\frac{L_1\cos\theta_3}{s},\qquad
c=-\frac{L_1\sin\theta_3}{s},\qquad
b=-\frac{L_2\cos\theta_2}{s},\qquad
d=\frac{L_2\sin\theta_2}{s}
```

With $`L_1/s=3`$ and $`L_2/s=4`$, the determinant becomes

```math
\det M=ad-bc=12\,\sin(\theta_2-\theta_3)
```

so $`\lvert\det M\rvert\le 12`$, and $`\det M=0`$ when $`\theta_2-\theta_3=k\pi`$.

---

## 7. Determinant as a Singularity Indicator

When $`\det M\to 0`$, $`\mathbf v_1`$ and $`\mathbf v_2`$ become parallel: the parallelogram flattens and the arm loses one planar direction of motion (the arm is nearly folded or stretched).

The elbow of the physical arm is offset by $`\varphi\approx15.5^\circ`$ from this condition ($`\psi=\theta_3+\varphi`$), so $`\det M`$ is a close **proxy** for the true elbow singularity, not an exact one.

The GUI shows a warning when

```math
\lvert\det M\rvert<1.5
```

---

## 8. Work Plane Mapping

Board coordinates $`(b_x,b_y)`$ lie in $`[-0.25,\,0.25]`$ m. Pen height $`h`$ is $`0`$ when engraving and $`h_{lift}=0.03`$ m when lifted.

**Flat (XY):**

```math
\mathbf P=\begin{bmatrix}X_{board}+b_y\\ -b_x\\ Z_{flat}+h\end{bmatrix}
```

**Vertical (YZ):**

```math
\mathbf P=\begin{bmatrix}X_{wall}-h\\ -b_x\\ Z_{wall}+b_y\end{bmatrix}
```

Defaults: $`X_{board}=0.95`$, $`Z_{flat}=0.45`$, $`X_{wall}=1.0`$, $`Z_{wall}=0.90`$ (meters).

Canvas pixel to board coordinate (canvas size $`N=360`$ px, board width $`W=0.5`$ m):

```math
b_x=\frac{u-N/2}{N/W},\qquad b_y=\frac{N/2-v}{N/W}
```

---

## 9. Motion Generation

The robot follows a queue of Cartesian waypoints $`\mathbf w_k`$ at feed rate $`v`$ with timestep $`\Delta t=0.03`$ s. Each tick moves a distance budget $`\delta=v\,\Delta t`$ in a straight line:

```math
\mathbf p_{i+1}=\mathbf p_i+\delta\,\frac{\mathbf w_k-\mathbf p_i}{\lVert\mathbf w_k-\mathbf p_i\rVert}
```

If the remaining distance is smaller than $`\delta`$, the waypoint is reached and the leftover budget moves on to the next waypoint. IK is solved at every sub-step.

Transitions between poses (mode switch, home pose) use cosine easing over $`N`$ frames:

```math
\tau(n)=\frac12-\frac12\cos\frac{\pi n}{N},\qquad
\mathbf q(n)=\mathbf q_0+\tau(n)\,(\mathbf q_1-\mathbf q_0)
```

---

## 10. Draw Mode

Each mouse stroke becomes the waypoint sequence

```math
(b_x,b_y,h_{lift})\ \to\ (b_x,b_y,0)\ \to\ \dots\ \to\ (b_x^{end},b_y^{end},h_{lift})
```

so the pen goes down at the first point, follows the stroke, and lifts at the end.

---

## 11. PNG Mode

1. Convert the image to grayscale $`G`$ (transparent areas become white).
2. Resize so the longest side is $`100`$ px, giving a $`w\times h`$ grid.
3. Threshold with $`\tau`$ (default $`128`$):

```math
B_{rc}=\begin{cases}1 & G_{rc}<\tau\\ 0 & \text{otherwise}\end{cases}
```

4. Pixel pitch (board is used at 90%):

```math
p=\min\!\left(\frac{0.9\,W}{w},\ \frac{0.9\,H}{h}\right)
```

5. Pixel centers, with row $`r`$ and column $`c`$:

```math
x_c=\Big(c-\frac{w-1}{2}\Big)p,\qquad y_r=\Big(\frac{h-1}{2}-r\Big)p
```

6. For each row, consecutive pixels with $`B_{rc}=1`$ form a run $`[s,e]`$. Each run is engraved from $`x_s-p/2`$ to $`x_e+p/2`$.
7. Rows are traversed in a boustrophedon (zigzag) order: odd rows are reversed to shorten travel.
8. Each run becomes four waypoints: lift, descend, cut, lift.

Engraving starts only after the user presses **Confirm and engrave**.

---

## 12. Dependencies

```bash
pip install mujoco numpy matplotlib pillow
```

## 13. Limitations

- Kinematic simulation only: no dynamics, cutting forces, or collision.
- Link sizes are visual estimates, not the dimensions of a real robot.
- IK uses a single elbow-up branch.
- Engraving is a visual trace, not material removal.
