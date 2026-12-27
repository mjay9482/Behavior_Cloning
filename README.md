# Autonomous Driving Lab: Classical vs. BC CNN vs. VLM vs. Hybrid VLA

Revisiting a classic end-to-end **Behavior Cloning (PilotNet-style CNN)** self-driving project and upgrading it into a portfolio showcase that compares:

1. **Classical Geometric Control** — Stanley Controller + curvature feedforward
2. **End-to-End Behavior Cloning** — NVIDIA PilotNet-style CNN with Huber loss & 3-camera recovery
3. **VLM Only (System-2)** — Semantic vision-language steering showing latency/phase-lag failure
4. **Hybrid VLA (System-2 + System-1)** — Natural-language planner paired with a fast 60 Hz controller & action-chunk horizon

---

## Interactive Browser Simulation (No Install Required)

Open [`sim/index.html`](sim/index.html) directly in any browser (or serve it via GitHub Pages):

- **3 tracks:** Alpine Hairpins, S-Curves, Circuit Oval
- **Click-to-perturb** or press **Perturb Lateral** to visualize recovery vs. $O(\varepsilon T^2)$ covariate shift
- **OOD Shadow + Obstacle Cone** toggle
- **Live Latency & Sensor Noise sliders**
- **Natural-language VLA instruction bar** (e.g., *"hug inside apex"*, *"keep right lane"*, *"slow for corners"*)
- **Virtual Dashcam (200×66 YUV crop) + Saliency overlay**, live cross-track error chart, VLM reasoning trace, and live math telemetry panel

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `sim/index.html` | Self-contained interactive portfolio simulation (HTML5 Canvas + JS, zero dependencies) |
| `BLOG_DRAFT.md` | Medium-ready blog post with math derivations, Mermaid diagram, and comparison table |
| `drive.py` | Fixed Udacity simulator bridge (numeric telemetry emit, CLI args, inference latency logging) |
| `templates/index.html` | Upgraded dark-mode telemetry dashboard |
| `train_v2.py` | Clean training script fixing validation augmentation, missing callbacks, and unused left/right cameras |
| `Behavior_Cloning .ipynb` | Original Keras/Colab training notebook |
| `model.h5` / `nvidia_model.h5` | Saved trained Keras weights |
| `driving_log.csv` & `IMG/` | Original recorded dataset (3,650 rows, 10,950 images across center/left/right cameras) |

> **Note on git branches:** This `main` branch contains the full project, saved models, plots, simulation, and blog draft. The `master` branch only holds the original raw data commit (`DATA`).

---

## Running the Improved Training / Bridge (Python)

```bash
# Train improved 3-camera PilotNet model
python train_v2.py --data-dir . --epochs 20 --out model_v2.h5

# Run with the Udacity simulator
python drive.py --model model_v2.h5 --speed-limit 15

# Optional: export Keras model for browser inference
pip install tensorflowjs
tensorflowjs_converter --input_format keras model_v2.h5 sim/web_model/
```
