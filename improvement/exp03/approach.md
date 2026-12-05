What you just proved about **variance and scaling ($k^2$)** directly unlocks **Experiment 0.3**.

Remember:
- Your `noise` has **mean `0` and std `1` (variance `1`)** in all 4 channels.
- Right now, [frozen.py](file:///Users/kuanw/Me/code/_learn/diffusion/vae/frozen.py#L12) multiplies the entire 4-channel latent tensor by **one single scalar** (`LATENT_SCALE = 1.127`) without centering or balancing the 4 channels individually.
- And your frozen VAE decoder was **only ever trained on real encoder latents**—if the U-Net's sampler outputs latents that are too shrunk or too blown out, the decoder translates that directly into muddy or "fried" pixels.

---

### Goal of Experiment 0.3: Audit the Latent Space & Sampling Manifold

You want to answer **two concrete questions** with numbers instead of guesses:

1. **Are the 4 real VAE channels actually balanced?**
   If one channel has std `1.4` and another has std `0.5`, remember your $k^2$ rule: the loud channel has **nearly 8× the variance** of the quiet channel! That means:
   - Your MSE training loss quietly prioritizes loud channels and neglects quiet channels.
   - Standard Gaussian `noise` (`std = 1`) completely drowns out quiet channels much earlier along `s` than loud channels.
   - If a channel has a non-zero mean (say `+0.6`), every trajectory has to fight a constant offset from zero-mean noise.

2. **Are your generated latents landing on the real VAE manifold across `g = 1, 3, 6`?**
   Comparing the distribution of **generated latents** (right before decoding) against **real validation latents** tells you numerically *why* `g = 1` looked muddy and `g = 6` looked fried in Exp 0.1:
   - If `g = 1` latents have **smaller std** than real latents → the sampler is under-confident and hugging the blurry mean.
   - If `g = 6` latents have **larger std or extreme tail values** (`p1`/`p99`, `min`/`max`) than real latents → CFG is literally shoving latents outside the range your VAE decoder knows how to decode cleanly!

---

### What Each Statistic Means

- **Per-channel `mean` (4 numbers):** Should be close to `0.0`. Big offsets mean the data cloud isn't centered on the noise cloud.
- **Per-channel `std` (4 numbers):** Should be close to `1.0` *and similar across all 4 channels*. Big spread across channels means unequal SNR and unequal MSE weighting during training.
- **Tail range (`1st percentile`, `99th percentile`, `min`, `max`):** Catches extreme outlier spikes that blow out highlights even when the overall mean looks fine.
- **Bonus — Spatial std across the `8×8` grid (border vs. center):** Computes std across images *at each fixed `(h, w)` cell*. This directly lets you see why your Exp 0.2 `s = 0.05` uncaptioned variance was `0.56` even though overall latent std is `1.0` (the border cells are nearly constant black background, while the center cells carry almost all the variance!).

---

### Step-by-Step Procedure (No Code)

1. **Measure the real latent distributions (`train_latents.npy` and `val_latents.npy`).**
   - Compute overall `mean` and `std`.
   - Compute **per-channel** `mean`, `std`, `p1`, `p99`, `min`, and `max` for channels `0, 1, 2, 3`.
   - *(Optional bonus)* Compute the `8×8` map of per-location std across images (averaging over the 4 channels) so you can see border vs. center variance.

2. **Generate a batch of raw latents with your frozen EMA checkpoint (`models/unet_best.pt`).**
   - Pick a decent sample from `val` captions (say `64` or `128` captions—enough that distribution stats aren't noisy), fixed seed, 50 Euler steps (matching Exp 0.1).
   - Run sampling at **`g = 1`**, **`g = 3`**, and **`g = 6`**—and grab the `(N, 4, 8, 8)` latents **before** passing them to the VAE decoder.
   - *(Optional bonus)* Also sample one batch with **empty captions** (`g = 1`, no text) to check whether your unconditional prior matches real latent stats!

3. **Build one side-by-side comparison table (and optional histogram plot).**
   - Put `real train`, `real val`, `gen g=1`, `gen g=3`, and `gen g=6` in the same table comparing overall + per-channel `mean`, `std`, `p1`, `p99`, `min`, and `max`.
   - If you like plotting (your Exp 0.2 chart was super clean!), a 4-panel figure—one panel per channel—overlaying the density/histogram of `real val` vs. `g=1`, `g=3`, `g=6` makes any shrinkage or tail-explosion jump right off the screen.

---

### How to Read What You Discover

| What you see in the numbers | What it means |
| :--- | :--- |
| Real latent channels have very different `mean` (far from `0`) or `std` (e.g., `0.5` vs `1.5`) | Single-scalar `LATENT_SCALE` is leaving channels unbalanced—the U-Net sees uneven SNR and uneven $k^2$ loss weights across channels |
| `gen g=1` has noticeably **lower `std`** than `real val` | Unguided sampling is collapsing slightly toward the average sprite (explains the muddy/soft `g=1` column in Exp 0.1) |
| `gen g=6` has noticeably **higher `std` or much wider `p1`/`p99`/`min`/`max`** than `real val` | High CFG is pushing latents out-of-distribution past what the VAE decoder ever saw (explains the fried highlights and color clipping at `g=6`) |
| `gen g=3` matches `real val` stats closely, yet images still look soft | The issue isn't global scale/clipping—it's higher-order structure (fine correlations between neighboring latent pixels) |

Go run Experiment 0.3 and drop the table/plot when you're ready—once we have these numbers, our entire Phase 0 microscope is complete!