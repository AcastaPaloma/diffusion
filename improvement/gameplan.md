Ran list workspace files
Analyzed unet.py:L1-125
Analyzed flow_matching.py:L1-31
Analyzed training.py:L1-213
Analyzed sample.py:L1-132
Analyzed text_conditioner.py:L1-39
Analyzed timestep_embedder.py:L1-48
Analyzed data.py:L1-58
Analyzed ema.py:L1-27
Analyzed utilities.py:L1-124
Analyzed minilm.py:L1-51
Analyzed precompute_latents.py:L1-49
Analyzed frozen.py:L1-41
Analyzed encoder.py:L1-95
Analyzed decoder.py:L1-89
Analyzed training.py:L1-313
Analyzed pack_info.json:L1-39
Analyzed grid.png
Analyzed grid_vae.png
Analyzed metrics.csv:L1-101
Analyzed status.json:L1-8
Analyzed metrics.csv:L1-101
Analyzed demo.py:L1-323
Analyzed precompute_text.py:L1-45
Analyzed loader.py:L1-71
Analyzed pack_dataset.py:L1-150

First, congrats—you already have a clean, working latent flow-matching pipeline, and your [grid.png](file:///Users/kuanw/Me/code/_learn/diffusion/samples/grid.png) and [grid_vae.png](file:///Users/kuanw/Me/code/_learn/diffusion/samples/grid_vae.png) show real semantic understanding (the lantern, owl, scale, pink dragon, teal book, and pot of soup are all recognizable).

Before jumping into random tweaks, the most important habit in ML is **diagnosing *which* bottleneck is hurting you right now**, then running **controlled, one-variable-at-a-time experiments**.

---

### What Your Current Results Already Tell Us

Looking closely at your sample grids, code, and training logs, four clues jump out immediately:

1. **The U-Net is the main bottleneck right now, not the VAE** (mostly).
   In [grid_vae.png](file:///Users/kuanw/Me/code/_learn/diffusion/samples/grid_vae.png), compare the `VAE` column to the `g=3` / `g=6` columns. The VAE preserves crisp silhouettes and outlines pretty well—though it *does* wash out tiny high-frequency color detail (look at the rainbow candies inside the *navy blue candy jar* turning into a tan blob). Meanwhile, the U-Net outputs are noticeably softer, muddier, and less structurally clean than the VAE ceiling.
2. **Your unguided (`g=1`) samples are weak, and high guidance (`g=6`) blows out highlights.**
   In [grid.png](file:///Users/kuanw/Me/code/_learn/diffusion/samples/grid.png), `g=1` is blobby and muddy, so you have to crank guidance up just to get structure—at which point whites and contrast clip (e.g., *open teal book*, *floral green storage box*). That is a classic sign of under-focused training along the noise trajectory + raw CFG overshooting the latent manifold.
3. **Your U-Net started overfitting around epoch 70.**
   In [metrics.csv](file:///Users/kuanw/Me/code/_learn/diffusion/logs/unet-20261202-232835/metrics.csv), `train_loss` kept dropping smoothly from `0.734` (epoch 60) down to `0.702` (epoch 99), while `val_loss_ema` bottomed out at epoch 72 (`0.7522`) and drifted slightly upward (`0.7532`). Seeing the exact same deterministic latent + caption pairs 100 times with zero augmentation lets the U-Net memorize.
4. **Attribute binding & fine structure struggle** (e.g., *orange rubik's cube*, *white painted stained glass window*, *gray spider* legs). That points toward your text representation, spatial awareness inside attention, and capacity.

---

### Your Step-by-Step Experiment Roadmap

Work through these phases in order—fastest feedback loops first, most invasive changes last. **Keep a fixed seed and a fixed eval grid for every experiment**, and only change one thing per run so you actually learn *why* something helped (or didn't).

#### Phase 0: Build Your Microscope (Before Changing Any Weights)
A single scalar `val_loss` hides almost everything in diffusion/flow models. Start by measuring *where* your current checkpoint fails:

- **Exp 0.1 — Audit your extra validation splits.**
  Look at [pack_info.json](file:///Users/kuanw/Me/code/_learn/diffusion/data/packed/pack_info.json): you already have `val_binding`, `val_unseen`, `val_patterns`, and `val_r6`. Generate grids on those splits with your current checkpoint.
  *What you'll learn:* Whether the weakness is memorizing shapes (`val`), binding adjectives to objects (`val_binding`), or generalizing to novel prompts (`val_unseen`).
- **Exp 0.2 — Decompose validation loss by timestep bucket.**
  In [training.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/training.py#L43-L58), `evaluate` averages MSE over all `s ∈ [0, 1]`. Break it into 5 or 10 bins of `s` (e.g., `0.0–0.2`, …, `0.8–1.0`).
  *What you'll learn:* Which part of the denoising trajectory is hardest—coarse layout (low `s`), mid-level geometry (middle `s`), or crisp pixel-art edges (high `s`).
- **Exp 0.3 — Compare generated latent statistics vs. real latent statistics.**
  Check the per-channel mean, std, and min/max of `train_latents.npy` vs. latents produced by [sample.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/sample.py) at `g=1`, `g=3`, and `g=6`.
  *What you'll learn:* Two things—(1) whether your 4 VAE channels are imbalanced (since [frozen.py](file:///Users/kuanw/Me/code/_learn/diffusion/vae/frozen.py#L12) uses a single scalar `LATENT_SCALE` rather than per-channel normalization), and (2) whether CFG is pushing generated latents outside the distribution the VAE decoder knows how to decode cleanly.

---

#### Phase 1: Free Sampling Experiments (Zero Retraining!)
These run in minutes on your existing `unet_best.pt` and teach you how flow-matching ODEs and guidance work:

- **Exp 1.1 — Higher-order ODE solver & step sweep.**
  [sample.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/sample.py#L55-L60) currently uses 1st-order Euler with uniform time spacing. Even though flow matching paths are trained to be straight, CFG curves the vector field, so Euler drifts off-path.
  *Try:* Compare Euler against a 2nd-order solver (Midpoint or Heun) at the **same total number of model evaluations** (e.g., 50 Euler steps vs. 25 Heun steps), and also compare 20 vs. 50 vs. 100 steps.
  *Hypothesis:* If 2nd-order or more steps sharpens edges, discretization error was hurting you. If they look almost identical, the error is inside the learned velocity field itself.
- **Exp 1.2 — Tame CFG oversaturation (Guidance Interval & CFG Rescaling).**
  Instead of applying constant `g=4` or `g=6` from `s=0` to `s=1`, try two classic techniques:
  1. **Guidance interval:** Apply `g > 1` only during the middle of sampling (for example `s ∈ [0.15, 0.85]`) and drop to `g = 1` near the endpoints.
  2. **CFG rescaling:** After computing the guided velocity, rescale its standard deviation partway back toward the conditional prediction's std so high guidance doesn't blow out brightness/saturation.
  *What to watch:* Compare `g=6` with and without these on the *open teal book* and *floral green storage box*—can you keep the strong prompt adherence without the blown-out whites?
- **Exp 1.3 — Non-uniform sampling time grid.**
  Try clustering more steps where the velocity field curves most (near `s=0` or near `s=1`, using a shifted/power time schedule instead of linear `linspace`).

---

#### Phase 2: Training Objective & Data Regularization (Highest ROI Retraining)
Once you've squeezed sampling, these changes keep your U-Net architecture identical so you can cleanly isolate their effect:

- **Exp 2.1 — Logit-Normal timestep sampling (huge flow-matching win).**
  In [flow_matching.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/flow_matching.py#L21-L22), `s` is drawn uniformly from `[0, 1]`. Uniform sampling wastes a lot of gradient updates near `s ≈ 0` (pure noise, easy average) and `s ≈ 1` (almost clean). Modern flow models (like Stable Diffusion 3) draw `s` from a **logit-normal** distribution so the model spends most of its capacity in the critical middle zone where structure and details are decided.
  *Important:* Keep your **validation** `s` distribution unchanged (or track per-bucket val loss from Exp 0.2) so your old and new runs stay apples-to-apples comparable!
- **Exp 2.2 — Per-channel latent normalization** *(if Exp 0.3 shows imbalanced channels)*.
  If the 4 latent channels have noticeably different means or stds, isotropic `N(0, I)` noise destroys quiet channels much earlier than loud channels. Standardizing each channel individually to mean 0, std 1 gives every channel an equal signal-to-noise schedule.
- **Exp 2.3 — Break the epoch-70 overfitting with free data diversity.**
  You have several unused sources of diversity already sitting in your repo:
  - **Alt captions:** [pack_info.json](file:///Users/kuanw/Me/code/_learn/diffusion/data/packed/pack_info.json#L11) shows ~40k training images have `caption_alt_id`, which [data.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/data.py#L40) currently ignores. Randomly choosing between primary and alt captions prevents caption memorization.
  - **VAE posterior sampling:** [precompute_latents.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/precompute_latents.py#L37) caches only the deterministic VAE `mean`. If you also cache `std` and sample `mean + std * eps` during U-Net training, you regularize the U-Net against overfitting exact latent points *and* teach it to handle the VAE's posterior uncertainty.
  - **Horizontal flip augmentation:** For captions that don't mention left/right, flipping doubles your dataset. *(Subtle pitfall to think about: don't blindly flip the `8x8` latent—verify whether your stride-2 conv encoder is flip-equivariant, or encode the flipped `32x32` image instead!)*
  - **Data hygiene:** Inspect the ~3k `n_magenta` rows and low-`purity` / weird-`flags` rows in `train_meta.parquet` to see if noisy samples are muddying the learned pixel-art style.

---

#### Phase 3: Conditioning & Architecture (Fixing Structure & Prompt Following)
Once the objective and data are clean, look closely at your [unet.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/unet.py) and [utilities.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/utilities.py):

- **Exp 3.1 — Text encoder ablation (MiniLM vs. CLIP).**
  You're currently using `all-MiniLM-L6-v2` (int8, trained for text-only sentence similarity via mean pooling). It's compact for the browser, **but** it was never trained to ground visual attributes like color, material, or geometry. You already have a CLIP conditioner in [text_conditioner.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/text_conditioner.py)!
  *Experiment:* Run a controlled test swapping MiniLM for CLIP (even just as a scientific upper bound) and compare `val_binding` and `val_unseen`. This will tell you directly how much of your prompt/color confusion comes from MiniLM vs. the U-Net.
- **Exp 3.2 — Fix two architectural blind spots in your blocks:**
  1. **Add 2D positional embeddings to `SpatialTransformer`:** Look at [utilities.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/utilities.py#L117-L120)—when you flatten `(H, W)` into tokens for self-attention, there is no explicit positional information. Self-attention only knows relative pixel location indirectly through conv boundary effects. Adding 2D sinusoidal positional embeddings (or RoPE) helps symmetric and structured sprites (*owls*, *spiders*, *windows*, *scales*).
  2. **Upgrade time conditioning from shift-only to scale-and-shift (AdaGN):** In [utilities.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/utilities.py#L38-L39), `t_emb` is only *added* to features. Predicting both a scale and a shift (`norm(h) * (1 + scale) + shift`) lets the network dynamically gate high-frequency channels differently at `s=0.1` vs. `s=0.9`. You can also experiment with adding the pooled text vector into `t_emb` so the ResBlocks know the global concept/color too.
- **Exp 3.3 — Model depth / capacity (or a small DiT).**
  Right now [unet.py](file:///Users/kuanw/Me/code/_learn/diffusion/unet/unet.py) has only **one** `ResidualBlock` per resolution level (most U-Nets use 2 per level with skip connections from each). Alternatively, since an `8x8` latent is only **64 tokens**, a small Diffusion Transformer (DiT) with AdaLN-Zero is a genuinely compelling comparison here—very fast on MPS and often sharper when token counts are this small.

---

#### Phase 4: Raising the Ceiling — The VAE (Or Skipping It!)
Only tackle this once your U-Net samples start looking nearly as sharp as the `VAE` column in [grid_vae.png](file:///Users/kuanw/Me/code/_learn/diffusion/samples/grid_vae.png):

- **Exp 4.1 — Diagnose why the VAE softens fine pixel art:**
  - [training.py](file:///Users/kuanw/Me/code/_learn/diffusion/vae/training.py#L28) uses **pure L1 loss**, which mathematically rewards predicting the median/average color when uncertain (turning tiny rainbow candies into tan). Adding an edge/gradient loss, perceptual loss, or small adversarial loss sharpens pixel art dramatically.
  - [decoder.py](file:///Users/kuanw/Me/code/_learn/diffusion/vae/decoder.py#L27) uses `ConvTranspose2d`, which is prone to subtle checkerboard artifacts—compare with nearest-neighbor upsample + conv (which you already used in your U-Net!).
  - **Latent capacity:** 4 channels at `8x8` is `12x` compression; bumping to 8 or 16 latent channels (as SD3/Flux did) dramatically raises fine-detail fidelity, at the cost of making the U-Net's job slightly harder (a great trade-off to experience firsthand!).
  - **Alpha channel:** [loader.py](file:///Users/kuanw/Me/code/_learn/diffusion/vae/loader.py#L41) drops alpha and trains on RGB against a black background, so dark sprite outlines collide with background black. Keeping RGBA (4 channels) gives the model an explicit silhouette channel.
- **Exp 4.2 — Challenge the whole assumption: Pixel-space flow matching.**
  At `32x32`, your images are tiny (the same size as CIFAR-10). Once you've improved the latent model, try training flow matching **directly on `32x32` pixels** (with zero VAE). Comparing latent-space vs. pixel-space quality, crispness of 1px outlines, and training speed will teach you more about latent diffusion trade-offs than any paper.

---

### Where to Start Right Now

Start with **Phase 0 (Experiments 0.1–0.3)**—no retraining needed, takes maybe 15–20 minutes:
1. Run your existing sampler on `val_binding` and `val_unseen` and visually inspect how they compare to `val`.
2. Measure per-channel mean/std of `train_latents.npy` vs. generated latents at `g=1, 3, 6`.
3. Compute your current checkpoint's validation loss split across 5–10 timestep buckets of `s`.

Tell me what numbers and patterns you find, and we'll interpret them together and pick your exact first change in Phase 1 or Phase 2!