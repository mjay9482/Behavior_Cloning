# From PilotNet to Vision-Language-Action: Revisiting My Old Behavior Cloning Self-Driving Project

> *Classical control, End-to-End CNNs, Vision-Language Models, and Hybrid VLAs — explained with math and tested head-to-head in an interactive browser simulation.*

A couple of years ago, I built a classic autonomous-driving **Behavior Cloning** project: record laps in the Udacity simulator, train an NVIDIA PilotNet-style CNN on `(image, steering_angle)` pairs, and let it drive via a Flask + SocketIO bridge.

Recently, I reopened the repo to turn it into a portfolio piece. What started as a quick cleanup turned into a much more interesting question:

**How does a tiny 2016-era end-to-end CNN stack up against classical geometric control (Stanley / Pure Pursuit) and modern Vision-Language Models (VLMs) / Vision-Language-Action (VLA) models — and why do real robotics stacks combine them?**

In this post, I’ll walk through:
1. The **real bugs** I caught when auditing my old code.
2. The **math** behind covariate shift, Huber loss, 3-camera recovery, and classical control.
3. Why **raw VLMs struggle** at closed-loop steering — and how **Hybrid VLAs** solve it.
4. An **interactive browser simulation** you can click around in to watch all four paradigms race on the same track.

---

## 1. Auditing My Old Repo (Honest Engineering Lessons)

Before adding anything flashy, I audited the original `main` branch (`Behavior_Cloning .ipynb`, `drive.py`, `templates/index.html`, and 10,950 recorded images across `center`, `left`, and `right` cameras). Three quiet bugs jumped out:

1. **Validation data was being randomly augmented.**  
   The notebook called `batch_generator(X_valid, y_valid, 100, 1)` — passing `istraining=1`. That meant validation loss was being measured on randomly zoomed, panned, darkened, and flipped frames instead of clean data.
2. **Callbacks were defined, never passed.**  
   `EarlyStopping` and `ReduceLROnPlateau` were configured nicely in one cell and completely omitted from `model.fit(...)` in the next.
3. **Two-thirds of the dataset was thrown away.**  
   The simulator recorded `left`, `center`, and `right` cameras (10,950 images total), yet only `center` (3,650 images) was loaded — missing the single best trick in Behavior Cloning: **synthetic recovery data**.
4. **Telemetry dashboard type bug.**  
   `drive.py` emitted `steering_angle`, `throttle`, and `speed` as strings, while `templates/index.html` called `.toFixed(4)` on them (a runtime `TypeError` in JS). It also referenced those variables outside the `if data:` branch.

I cleaned all of those up in `train_v2.py`, `drive.py`, and `templates/index.html`.

---

## 2. The Math Behind Behavior Cloning (and Why It Drifts)

### Supervised Learning vs. Compounding Error (Covariate Shift)
In Behavior Cloning, we collect expert pairs $(I_t, \delta_t^*)$ and train a policy $\pi_\theta(I_t) \approx \delta_t^*$ by minimizing empirical loss over the *expert's* state distribution $d_{\pi^*}$:

$$\theta^* = \arg\min_\theta \; \mathbb{E}_{(s, a^*) \sim d_{\pi^*}} \big[\,\ell(\pi_\theta(s), a^*)\,\big]$$

The catch is **distribution shift at test time**. Suppose our CNN makes a tiny per-step steering mistake of probability $\varepsilon$. Under standard i.i.d. assumptions, total error over a horizon $T$ grows linearly as $O(\varepsilon T)$.

In closed-loop driving, however, one tiny mistake puts the car in a slightly unusual position *never seen in the training data*, making the next mistake *more* likely. In the worst case (Ross et al., DAgger), the expected cumulative error grows **quadratically**:

$$\mathbb{E}\!\left[\sum_{t=1}^{T} \ell\!\big(\pi_\theta(s_t)\big)\right] = O(\varepsilon T^2)$$

That single equation explains why a model with great validation loss can still drive straight into a ditch.

### Why Huber Loss Instead of MSE?
Human driving logs are noisy — a driver might jerk the wheel for one frame or hesitate entering a turn. MSE squares outliers, pulling predictions harshly off course. My network uses **Huber loss**:

$$L_\delta(e) = \begin{cases} \frac{1}{2} e^2 & |e| \le \delta \\ \delta\left(|e| - \frac{1}{2}\delta\right) & |e| > \delta \end{cases}$$

Near zero error, it behaves like smooth MSE for crisp lane-centering; for large noisy spikes, it behaves like linear MAE so outliers don’t dominate the gradient.

### 3-Camera Recovery Geometry
Why do `left` and `right` cameras fix covariate shift so effectively? A camera mounted at lateral offset $d$ from the center sees the lane shifted as if the car had drifted off-center. To steer back toward a point at lookahead distance $L$, the small-angle recovery correction is:

$$\alpha \approx \arctan\!\left(\frac{d}{L}\right)$$

So if the human steered $\delta$ on the center frame, we label:
- Left camera: $\delta_{\text{left}} = \text{clip}(\delta + \alpha, -1, 1)$
- Right camera: $\delta_{\text{right}} = \text{clip}(\delta - \alpha, -1, 1)$

With zero extra driving, we triple the dataset from **3,650** to **10,950** frames and explicitly teach the policy how to recover when off-center.

---

## 3. Physics & Classical Baseline: Kinematic Bicycle + Stanley Control

To compare learned policies fairly against classical robotics, our simulation uses the **Kinematic Bicycle Model**:

$$\dot{x} = v \cos\psi, \qquad \dot{y} = v \sin\psi, \qquad \dot{\psi} = \frac{v}{L}\tan\delta$$

where $(x, y)$ is position, $\psi$ is heading, $v$ is speed, $L$ is wheelbase, and $\delta$ is front-wheel steering angle.

Our classical baseline is the **Stanley Controller** (used on Stanford’s DARPA Grand Challenge vehicle) plus a curvature feedforward term:

$$\delta = \psi_e + \arctan\!\left(\frac{-k\,e_y}{v + k_s}\right) + \kappa L$$

- $e_y$: signed cross-track error (distance from centerline)
- $\psi_e$: heading error relative to road tangent
- $\kappa$: road curvature at the current point
- $k, k_s$: gain and softening constant preventing division by zero at low speed

It runs in **< 1 ms**, needs **zero training data**, and is 100% interpretable — *as long as* perception accurately hands it $(e_y, \psi_e, \kappa)$.

---

## 4. Classical vs. BC CNN vs. VLM vs. Hybrid VLA

| Paradigm | Mapping | Latency / Control Rate | Strengths | Failure Mode |
| :--- | :--- | :--- | :--- | :--- |
| **Classical (Stanley)** | $(e_y, \psi_e, \kappa) \mapsto \delta$ | < 1 ms (100+ Hz) | Exact, deterministic, tiny compute | Fails if lane perception degrades |
| **End-to-End BC (CNN)** | $I_t \mapsto \hat{\delta}_t$ | ~10–15 ms (30–60 Hz) | Fast closed-loop, no hand-coded rules | Covariate shift $O(\varepsilon T^2)$, OOD brittleness, no language |
| **VLM Only (System-2)** | $(I_t, \text{prompt}) \mapsto \delta_t$ | ~300–1000 ms (1–3 Hz) | Semantic reasoning (*"cone ahead"*) | Phase lag & oscillation at high speed |
| **Hybrid VLA (Sys-2 + Sys-1)** | $(I_t, \ell) \mapsto z_{\text{plan}} \mapsto a_{t:t+H}$ | Plan ~2–5 Hz, Control 60 Hz | Language-steerable, obstacle-aware, smooth | Higher system complexity & compute |

### The Architecture Behind Hybrid VLA

```mermaid
flowchart LR
    I["Camera Frame I_t"] --> VLM["System-2: VLM Planner (slow, semantic)"]
    L["Language Instruction l"] --> VLM
    VLM -->|"lane bias, speed scale, hazard intent"| S1["System-1: Fast Controller / Action Chunk Head (60 Hz)"]
    I --> S1
    S1 -->|"steering & throttle a_{t:t+H}"| Car["Vehicle Dynamics"]
```

When a slow VLM tries to steer directly at ~420 ms latency, the car drives **blind between frames**. Entering a sharp hairpin, the steering angle it outputs is already stale — creating textbook phase lag and oscillation.

A **Hybrid VLA** splits responsibilities:
- **System-2 (VLM)** decides *what* to do semantically (*"hug inside apex"*, *"cone ahead — shift right"*, *"slow for corners"*).
- **System-1 (Fast BC / Classical controller)** executes smooth steering at 60 Hz using the predicted **action-chunk horizon** $a_{t:t+H}$.

---

## 5. Try the Interactive Simulation

Open `sim/index.html` in any browser (zero build step, zero install). Things worth trying for screenshots/GIFs in your post:

1. **Hit “Perturb Lateral”** with `BC 3-Cam Recovery: OFF` vs `ON` — watch covariate shift happen live.
2. **Drag the VLM Inference Latency slider** from `120 ms` up to `700 ms` — watch the amber VLM car start oscillating violently in hairpins while the purple Hybrid VLA stays smooth.
3. **Toggle “OOD Shadow + Cone”** — watch how the BC CNN drifts in low-contrast shadows while Hybrid VLA shifts around the obstacle cone.
4. **Type natural-language commands** into the VLA bar (`"hug inside apex"`, `"keep left lane"`, `"fast aggressive pace"`, `"slow for corners"`).

---

## 6. Exporting the Real `model.h5` to Run in the Browser

If you want to swap the simulated BC CNN policy for your actual trained Keras weights from `origin/main:model.h5` (or a newly trained `model_v2.h5`):

```bash
pip install tensorflowjs
tensorflowjs_converter --input_format keras model_v2.h5 sim/web_model/
```

---

## Key Takeaways

- **Classical control is still undefeated** at fast, exact low-level tracking when state is known.
- **Behavior Cloning CNNs** are remarkably compact and fast — and most of their failures come from **data distribution shift**, not model size.
- **VLMs give us reasoning and language steerability**, not raw millisecond steering.
- The winning architecture isn't "replace everything with an LLM" — it's **System-2 semantics + System-1 control**.

If you enjoyed this breakdown, check out the interactive simulator and full code in the repository!
