import math, random
from math import comb, erf, sqrt, log, exp

# ---------- 1. verify flow-matching identities on an empirical 1D distribution ----------
pts = [-1.0, 0.5, 2.0]
def post_w(x, t):
    lw = [-(x - t*xi)**2 / (2*(1-t)**2) for xi in pts]
    m = max(lw); w = [exp(l-m) for l in lw]; s = sum(w)
    return [wi/s for wi in w]
def vstar(x, t):
    w = post_w(x, t)
    x1hat = sum(wi*xi for wi, xi in zip(w, pts))
    return (x1hat - x)/(1-t), x1hat
def logp(x, t):
    s = 0.0
    for xi in pts:
        s += exp(-(x - t*xi)**2/(2*(1-t)**2))/((1-t)*sqrt(2*math.pi))
    return log(s/len(pts))
t, x = 0.4, 0.3
v_closed, x1hat = vstar(x, t)
h = 1e-5
score = (logp(x+h, t) - logp(x-h, t))/(2*h)
v_score = (x + (1-t)*score)/t
# Monte Carlo conditional expectation of (x1 - x0) given x_t ~= x
random.seed(0)
num = den = 0.0
for _ in range(4_000_000):
    x1 = random.choice(pts); x0 = random.gauss(0, 1)
    xt = (1-t)*x0 + t*x1
    if abs(xt - x) < 0.01:
        num += (x1 - x0); den += 1
print("closed-form v*       :", round(v_closed, 4))
print("score-form v         :", round(v_score, 4))
print("Monte-Carlo E[x1-x0|x]:", round(num/den, 4), "(n=%d)" % den)

# CFG identity: guided v from guided score equals linear combo of v's (affine in score, x-coeff sums to 1)
w_ = 3.0
s_c, s_u = score, 0.7*score - 0.2
v_c = (x + (1-t)*s_c)/t; v_u = (x + (1-t)*s_u)/t
v_from_score = (x + (1-t)*(s_u + w_*(s_c - s_u)))/t
print("CFG lin-combo of v   :", round(v_u + w_*(v_c - v_u), 6), " from guided score:", round(v_from_score, 6))

# ---------- 2. logit-normal t distribution ----------
def Phi(z): return 0.5*(1+erf(z/sqrt(2)))
lg = lambda p: log(p/(1-p))
print("P(t in [0.10,0.90]) =", round(Phi(lg(.9)) - Phi(lg(.1)), 4))
print("P(t in [0.25,0.75]) =", round(Phi(lg(.75)) - Phi(lg(.25)), 4))
print("P(t<0.02 or >0.98)  =", "%.2e" % (2*Phi(lg(.02))))

# ---------- 3. spot-check detection probability (hypergeometric) ----------
N, n = 3000, 300
for m in (15, 30, 60, 150):
    p0 = comb(N-m, n)/comb(N, n)
    # P(see >=3 of m bad)
    p_le2 = sum(comb(m, k)*comb(N-m, n-k) for k in range(3))/comb(N, n)
    print(f"bad={m:4d} ({100*m/N:.1f}%)  P(>=1 seen)={1-p0:.4f}  P(>=3 seen)={1-p_le2:.4f}")
p=0.10
hw = 1.96*sqrt(p*(1-p)/n)*sqrt(1-n/N)
print("95% half-width at p=0.10, n=300, N=3000:", round(hw, 4))

# ---------- 4. parameter & FLOP accounting ----------
def count(d, L, H, patch=2, C=4, text_dim=384, cross=False, Lt=32, N=256, mlp=4, adaln_single=False):
    dh = d // H
    P = {}
    P['patch_embed'] = patch*patch*C*d + d
    P['time_mlp'] = 256*d + d + d*d + d
    P['text_pool_proj'] = text_dim*d + d
    P['null_pool'] = d
    per = 0
    per += 0 if adaln_single else (6*d*d + 6*d)             # adaLN modulation
    per += 3*d*d + 3*d + d*d + d + 2*dh                      # attn qkv, out, qk-norm scales
    per += mlp*d*d + mlp*d + 9*mlp*d + mlp*d + mlp*d*d + d  # fc1, dwconv 3x3 (+bias), fc2
    if cross:
        per += 4*d*d + 4*d + 2*d                            # q,k,v,o + LN affine
    P['blocks'] = per*L
    if cross:
        P['text_tok_proj'] = text_dim*d + d
        P['null_tok'] = d
    P['final'] = 2*d*d + 2*d + d*patch*patch*C + patch*patch*C
    total = sum(P.values())
    # forward FLOPs per sample (multiply-add = 2 FLOPs)
    f_lin = 2*N*((3*d*d + d*d) + 2*mlp*d*d)                  # qkv+out, fc1+fc2
    f_att = 4*N*N*d                                          # QK^T and AV
    f_dw = 2*N*9*mlp*d
    f_cross = 0
    if cross:
        f_cross = 2*N*d*d*2 + 2*Lt*d*d*2 + 4*N*Lt*d          # q,o over N; k,v over Lt; scores+AV
    f_mod = 0 if adaln_single else 2*6*d*d
    fb = f_lin + f_att + f_dw + f_cross + f_mod
    fwd = fb*L + 2*N*patch*patch*C*d + 2*N*d*patch*patch*C
    return total, per, fwd, P

print()
for name, d, L, H in (("Tiny", 192, 6, 3), ("Small", 256, 8, 4), ("Base", 384, 12, 6)):
    for cross in (False, True):
        tot, per, fwd, P = count(d, L, H, cross=cross)
        print(f"{name:5s} d={d} L={L} H={H} cross={cross!s:5s} params={tot/1e6:6.2f}M  per_block={per/1e6:5.2f}M  fwdGFLOPs={fwd/1e9:6.2f}  "
              f"int8={tot/1e6:5.1f}MB fp16={2*tot/1e6:5.1f}MB")
tot, per, fwd, P = count(256, 8, 4)
print("Small breakdown:", {k: v for k, v in P.items()})
print("Small fwd GFLOPs", fwd/1e9, " train step (B=128, 3x):", 128*3*fwd/1e12, "TFLOP")
for R in (1.0, 1.5, 3.0):
    s = 128*3*fwd/(R*1e12)
    print(f"  sustained {R} TFLOP/s -> {s:.2f} s/step ; 50k steps = {50000*s/3600:.1f} h ; 100k = {100000*s/3600:.1f} h")
print("  A100 @ 40 TFLOP/s sustained -> 100k steps =", round(100000*128*3*fwd/(40e12)/3600, 2), "h")
# sampling
for steps in (16, 24, 32):
    print(f"sampling {steps} Euler steps with CFG: NFE={2*steps}, GFLOPs={2*steps*fwd/1e9:.0f}")

# MiniLM-L6 (all-MiniLM-L6-v2) accounting
h, ff, Lm, V = 384, 1536, 6, 30522
emb = V*h + 512*h + 2*h + 2*h
layer = 4*(h*h + h) + 2*h + (h*ff + ff) + (ff*h + h) + 2*h
print("MiniLM word-emb", V*h/1e6, "M; layers", Lm*layer/1e6, "M; total", (emb + Lm*layer)/1e6, "M")
print("MiniLM fwd GFLOPs for 24 tokens:", 2*Lm*(4*h*h + 2*h*ff)*24/1e9)
print("pruned vocab 8k -> params", (8000*h + 512*h + Lm*layer)/1e6, "M")

# quantization SQNR
delta_over_sigma = 4/127
print("int8 per-channel SQNR (max=4 sigma):", round(10*math.log10(12/(delta_over_sigma**2)), 1), "dB")
# EMA half-life
for b in (0.999, 0.9995, 0.9999):
    print("EMA beta", b, "half-life steps", round(math.log(0.5)/math.log(b)))
print("steps/epoch @B=128, 3000 imgs:", 3000/128, " epochs in 100k steps:", 100000*128/3000)
