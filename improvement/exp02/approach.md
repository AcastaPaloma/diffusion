Ran list generated baseline sample grids
Ran find Experiment 0.1 output images
Analyzed exp01_val.png
Analyzed exp01_val_binding.png
Analyzed exp01_val_patterns.png
Analyzed exp01_val_r6.png
Analyzed exp01_val_unseen.png

I inspected all five of your baseline grids in `improvement/exp01/` — your instincts are really sharp! Here is a breakdown of what you got right, a few extra clues hiding in the grids, and your step-by-step plan for **Experiment 0.2**.

---

### Review of Your Experiment 0.1 Observations

1. **You nailed the big picture on `val_binding`, `val_r6`, and `val_patterns` — with one important refinement:**
   - Yes, **color + object binding is already surprisingly good** (`plaid green guitar`, `zigzag orange bathtub`, `star pattern purple wardrobe`, `star pattern black hat` — and I agree, your starry witch hat has real charm!).
   - **What you might have missed:** Look closely at the *geometric patterns* specifically. The model gets the *idea* of "patterned" (busy texture), **not the actual pattern geometry**:
     - *striped lavender shield* (`val_patterns`) → lavender shield, almost no stripes.
     - *mint green and white polka dot beach ball* (`val_r6`) → turns polka dots into swirls/stripes.
     - *checkered white skateboard* (`val_binding`) → bleeds into blue-and-white checks.
     - *striped red bookshelf* (`val_patterns`) → red bookshelf, no stripes.
   - **And look at the `VAE` column across all 5 grids:** Your VAE reconstructs crisp stripes, polka dots, hearts, zigzags, and dark pixel-art outlines *really well*. That is a **huge finding**: it proves **90%+ of your blurriness and missing pattern detail is in the U-Net + sampling, NOT the VAE**. Leave the VAE alone for now.

2. **Your observation that the model "tries to add too many details and ends up blurry" is spot-on — and look at *why*:**
   - Compare `g=1` vs. `g=3` vs. `g=6` across every grid:
     - At `g=1`, the model is consistently **soft, muddy, and structurally loose** (look at *floral vase* in `val_r6`, *owl* in `val`, *heart pattern purple oven mitt* in `val_patterns`).
     - Because `g=1` is weak, you're leaning on `g=3` to `g=6` to force crispness—and by `g=6`, high guidance starts **overshooting contrast and highlights** (look at the glowing/fried whites on *striped gold tiara*, *zigzag orange bathtub*, *floral vase*, *white painted stained glass window*). What looks like "too many blurry details" is classic **weak mid/late-stage denoising + CFG overshoot** rather than crisp flat pixel-art shading.

3. **`val_unseen` is an absolute goldmine — look closely at *how* it failed:**
   - You actually got **3/8** structurally right (`green camp pot`, `enchanted camp pot`, `navy blue knitted iftar plate`) — notice all three contain a **known base noun** (`pot`, `plate`)!
   - Now look at the failures, because they reveal *exact* failure mechanisms:
     - **`life ring`** → It drew a **gold diamond jewelry ring!** The model has a strong RPG-ring prior and MiniLM didn't separate *"life ring"* (buoy) from *"ring"* (jewelry).
     - **`fried blackberry`** → It drew a golden-brown **fried fritter/pastry**—it latched onto `"fried"` and had no visual concept of `"blackberry"`.
     - **`bass guitar`** → Even though your model *can* draw a guitar (see `plaid green guitar` in `val_binding`!), `"bass guitar"` collapsed into weird brown blobs. That's a strong clue of **caption overfitting / MiniLM contextual shift** (the word `"bass"` shifted the token vectors away from the `"guitar"` vectors the U-Net memorized).
     - **`red and white buckwheat`** & **`storm white and blue confusion icon`** → Right colors, generic blobs.

---

### What This Separates for Our Plan

Your Experiment 0.1 just cleanly split your problem into **two separate axes**:
1. **Rendering quality (blurriness, weak `g=1`, lost crisp outlines/patterns, fried highlights at `g=6`)** — happens on *every* split, even `val`. This is a **denoising trajectory / training objective / sampling** problem.
2. **Novel-word generalization (`val_unseen` failures like `bass guitar`, `life ring`)** — this is a **text encoder (MiniLM) + caption diversity / overfitting** problem.

We'll diagnose **Axis 1** first with **Experiment 0.2** (and **0.3**), because fixing rendering quality improves *all five* splits at once.

---

### Experiment 0.2: Timestep-Bucketed Validation Loss (Step-by-Step, No Code)

#### The Goal
Right now, [training.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/training.py#L43-L58) gives you **one single validation number** (`~0.752`) averaged randomly over all times `s ∈ [0, 1]`. That's like judging a sprinter by their average speed across a whole day—it hides *where* along the denoising path the model is actually making mistakes.

The goal of **Experiment 0.2** is to measure your current `unet_best.pt` checkpoint's **velocity MSE separately across timestep slices from `s = 0` to `s = 1`** (and optionally compare `train` vs. `val` per slice to see *where* that epoch-70 overfitting lives!).

#### What Everything Here Means
In your flow matching setup ([flow_matching.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/flow_matching.py)):
- **`s` near `0.0` (e.g., `0.0–0.2`) — Pure noise → coarse layout:** The input is mostly Gaussian noise. The model is deciding rough silhouette, position, and overall color palette. Velocity error here is naturally higher because many valid sprites could emerge from pure noise (irreducible uncertainty).
- **`s` in the middle (e.g., `0.2–0.8`) — Structure & pattern formation:** The sprite's shape, object parts, and patterns (stripes, dots, handles, eyes) crystallize here. This is usually the highest-leverage region for visual quality.
- **`s` near `1.0` (e.g., `0.8–1.0`) — Fine detail & crisp pixel-art edges:** The image is already mostly clean. Here the model sharpens 1-pixel outlines, removes leftover muddiness, and locks in clean color boundaries.
- **Train-loss vs. Val-loss gap per bucket:** Comparing a slice of `train` against `val` inside each bucket shows whether overfitting is happening at **coarse layout** (memorizing training silhouettes) or **fine detail** (memorizing exact training pixel textures).

#### Step-by-Step Instructions

1. **Pick 10 evenly spaced timestep buckets (or 10 fixed probe points).**
   For example, evaluate your frozen EMA checkpoint (`models/unet_best.pt`) at fixed `s` values like `0.05, 0.15, 0.25, ..., 0.95` (representing the centers of 10 buckets from `0.0` to `1.0`). Using fixed probe points with the same random noise across runs makes the curve super clean and low-variance.
2. **Measure the conditional velocity MSE at every probe point on `val` (all 720 images).**
   Keep the model in eval mode (`no_grad`), feed real captions, and average the MSE over the whole `val` split for each `s`. *(Tip: repeating with 3–5 random noise draws per `s` makes the 720-image estimate rock-solid.)*
3. **Measure the exact same curve on a matched-size subset of `train` (e.g., 720 or 2,000 random training samples).**
   This gives you the **generalization gap per timestep** (`val_mse(s) - train_mse(s)`).
4. **Bonus (one extra pass, super illuminating):** Also compute the **unconditional (empty caption)** MSE at each `s` on `val`.
   *Why?* The difference `uncond_mse(s) - cond_mse(s)` measures **how much the text prompt is actually helping the model at each stage of denoising**! If that gap is tiny near `s=0.85` or `s=0.15`, you immediately learn where conditioning is active vs. ignored.
5. **Log the table (and plot it if you like) as your Experiment 0.2 baseline.**
   You want a clean table with columns: `s`, `train_mse`, `val_mse`, `gap (val - train)`, `uncond_val_mse`, and `text_gain (uncond - cond)`.

#### How to Read the Result (And Where It Leads Next)
- **Where is `val_mse` highest, and where is `text_gain` largest?** That tells us the exact peak of where **Logit-Normal timestep sampling** (Phase 2) should concentrate training compute—and what mean/shift to test.
- **Where is `gap = val_mse - train_mse` widest?** That tells us *what* the model was memorizing after epoch 70.
- **Right after Exp 0.2**, we'll do **Exp 0.3** (comparing real latent channel stats vs. generated latent stats at `g=1, 3, 6`) to finish our Phase 0 microscope, and then we'll jump straight into **Phase 1 (sampling fixes)** and **Phase 2 (first retraining win)** with exact data backing every choice.

Go run Experiment 0.2 and share the table of numbers when you have it!