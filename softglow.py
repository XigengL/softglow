#!/usr/bin/env python3
"""
Soft Glow — Fusion Soft Glow & Oniric implementations.

    Fusion   sigmoid threshold → 2-layer Gaussian blur → gain → SoftLight/Screen
    Oniric   sigmoid threshold → 3-layer Gaussian blur → gain → SoftLight/Screen

Mathematical overview
---------------------
1. **Highlight extraction** — sigmoid soft threshold

       M = 1 / (1 + exp(-k·(I - T)))
       I_src = I · M

   where I = BT.709 luminance, T = threshold midpoint, k = steepness.

2. **Glow diffusion** — multi-scale Gaussian blur (separable, zero ringing)

       Fusion:  G_blend = (1-α)·(I_src ∗ G_σ₁) + α·(I_src ∗ G_σ₂)
       Oniric:  G_bloom = wc·G_c + wm·G_m + wo·G_o

3. **Gain amplification** — linear gain followed by simple clip

       G_final = clip(G · gain, 0, 1)

   Simple clip is deliberate: no nonlinear compression curves, no self-limiting
   formulas — those introduce sharp knees and local artifacts.

4. **Layer blending**

       Inner — SoftLight (biased to [0.5, 1.0] so it only lightens) or Screen
       Outer — Screen (always additive, amplifies scattering)

       SoftLight(A,B) = B + (2A-1)·(B-B²)
       Screen(A,B)    = 1 - (1-A)(1-B)

All computation in linear space (sRGB → linear → process → linear → sRGB).
Gaussian blur only throughout — separable, C-optimised, zero ringing.
"""

import argparse
import numpy as np
from PIL import Image
from scipy import ndimage

# ═══════════════════════════════════════════════════════════════
#  Color space — sRGB ↔ linear
#
#  sRGB is the standard image encoding but has a nonlinear transfer
#  function.  All blending math must happen in linear light or the
#  results are physically wrong (e.g. 0.5 sRGB + 0.5 sRGB ≠ 1.0 light).
#  We convert on the way in and out.
# ═══════════════════════════════════════════════════════════════

def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    """sRGB [0,1] → linear [0,1] using the IEC 61966-2-1 transfer function."""
    lo = img <= 0.04045               # linear segment threshold
    out = np.empty_like(img)
    out[lo] = img[lo] / 12.92         # linear region (very dark values)
    out[~lo] = ((img[~lo] + 0.055) / 1.055) ** 2.4  # power region (γ ≈ 2.4)
    return out


def linear_to_srgb(img: np.ndarray) -> np.ndarray:
    """Linear [0,1] → sRGB [0,1] using the IEC 61966-2-1 transfer function."""
    lo = img <= 0.0031308             # linear segment threshold
    out = np.empty_like(img)
    out[lo] = img[lo] * 12.92         # linear region
    out[~lo] = 1.055 * (img[~lo] ** (1.0 / 2.4)) - 0.055  # power region
    return out


# ═══════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════

def luminance(linear_rgb: np.ndarray) -> np.ndarray:
    """BT.709 luminance from linear RGB (H, W, 3).

    BT.709 coefficients match sRGB primaries.  We use these rather than
    BT.601 (0.299/0.587/0.114) because sRGB images are encoded for BT.709
    displays.
    """
    return (0.2126 * linear_rgb[:, :, 0] +
            0.7152 * linear_rgb[:, :, 1] +
            0.0722 * linear_rgb[:, :, 2])


def sigmoid_threshold(lum: np.ndarray, T: float, k: float) -> np.ndarray:
    """Soft highlight extraction via sigmoid.

        I_src = lum / (1 + exp(-k·(lum - T)))

    * T (threshold)  — luminance where the sigmoid crosses 0.5.
    * k (steepness)  — controls the transition width.  k=15 means the
      transition from ~0.1 to ~0.9 spans about (T - 0.15, T + 0.15).

    Unlike a hard threshold (which creates ringing when blurred), the
    sigmoid produces a smooth gradient that stays smooth after convolution.
    """
    return lum / (1.0 + np.exp(-k * (lum - T)))


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur on a single-channel float image.

    Uses scipy.ndimage.gaussian_filter which is:
    - Separable (O(n) not O(n²)), implemented in C.
    - Zero ringing — a Gaussian has no negative lobes, so no overshoot.
    - truncate=3.5 clips the kernel at ±3.5σ (covers >99.9% of the mass).

    sigma ≤ 0.5 is treated as a no-op since the kernel would be smaller
    than a pixel.
    """
    if sigma <= 0.5:
        return img
    return ndimage.gaussian_filter(img, sigma=sigma, truncate=3.5)


# ═══════════════════════════════════════════════════════════════
#  Blending operators
#
#  Both operators work element-wise on RGB float arrays in [0, ∞).
#  Values may exceed 1.0 (HDR) — the final clip in apply_glow handles it.
# ═══════════════════════════════════════════════════════════════

def blend_softlight(base: np.ndarray, glow: np.ndarray) -> np.ndarray:
    """Photoshop-style SoftLight blend.

        SoftLight(A,B) = B + (2A-1)(B-B²)

    * A = glow layer, B = base layer.
    * A = 0.5 is neutral (result = B).
    * A > 0.5 lightens, A < 0.5 darkens.

    The glow layer MUST be pre-biased so that "no glow" maps to ≥ 0.5.
    This is done by make_glow_rgb() — glow values of 0 become 0.5,
    ensuring SoftLight only ever lightens the image.
    """
    return base + (2.0 * glow - 1.0) * (base - base * base)


def blend_screen(base: np.ndarray, glow: np.ndarray) -> np.ndarray:
    """Screen blend — pure additive, never darkens.

        Screen(A,B) = 1 - (1-A)(1-B)

    Equivalent to inverting both layers, multiplying, and inverting back.
    Naturally protects highlights: as base → 1, the blend contribution → 0.
    Used for the outer/scattering glow layer.
    """
    return 1.0 - (1.0 - base) * (1.0 - glow)


# ═══════════════════════════════════════════════════════════════
#  Glow layer assembly
# ═══════════════════════════════════════════════════════════════

def make_glow_rgb(glow_1ch: np.ndarray, strength: float,
                  blend_mode: str) -> np.ndarray:
    """Convert single-channel glow (H,W) → RGB (H,W,3), strength applied.

    This is a pure-former: the glow values themselves are not altered here
    beyond strength scaling and (for softlight) the neutral-point bias.

    ``softlight``
        Maps glow from [0, 1] → [0.5, 0.5 + 0.5·strength].
        Black glow (0) → 0.5 = no SoftLight effect.
        White glow (1) → 0.5 + 0.5·strength = maximum lightening.
        The 0.5 bias is essential — without it, SoftLight's dark-glow
        regions would actively darken the image.

    ``screen``
        Simple linear scaling: glow * strength.  Screen never darkens
        regardless of input value, so no bias is needed.
    """
    if blend_mode == "softlight":
        # 0 → 0.5 (neutral),  1 → 0.5 + 0.5·strength (lighten)
        g = 0.5 + glow_1ch * 0.5 * strength
    else:
        # screen: linear scaling, always safe
        g = glow_1ch * strength
    return np.dstack([g.clip(0, 1)] * 3)


# ═══════════════════════════════════════════════════════════════
#  Fusion Soft Glow
#
#  Reference: analogous to DaVinci Resolve / Fusion's "Soft Glow" node.
#  Two-layer Gaussian PSF with α-weighted blend.
#  Inner layer (small σ) provides tight highlight wrap.
#  Outer layer (large σ) provides broad scattering.
# ═══════════════════════════════════════════════════════════════

def fusion_soft_glow(
    base: np.ndarray,
    T: float = 0.5,
    k: float = 15.0,
    sigma1: float = 3.0,
    sigma2: float = 22.0,
    alpha: float = 0.55,
    gain: float = 4.0,
    strength: float = 0.6,
    inner_blend: str = "softlight",
) -> np.ndarray:
    """Fusion Soft Glow — 2-layer Gaussian PSF.

    Parameters
    ----------
    base : (H,W,3) float32   Linear RGB image in [0, ∞).
    T : float                Sigmoid threshold midpoint [0,1].
    k : float                Sigmoid steepness.
    sigma1 : float           Inner Gaussian σ (px).  Small → tight wrap.
    sigma2 : float           Outer Gaussian σ (px).  Large → scattering.
    alpha : float            Layer blend [0,1].  0 = all inner, 1 = all outer.
    gain : float             Multiplier after blur, before clip.
    strength : float         Blend opacity [0,1].
    inner_blend : str        "softlight" or "screen".

    Returns
    -------
    (H,W,3) float32          Glow-blended linear RGB (may contain HDR > 1.0).
    """
    # Step 1: extract highlights from luminance
    lum = luminance(base)
    i_src = sigmoid_threshold(lum, T, k)

    # Step 2: two scales of Gaussian blur
    # Small blur → tight highlight glow ("inner wrap")
    # Large blur → broad scattering ("outer glow")
    G1 = gaussian_blur(i_src, sigma1)
    G2 = gaussian_blur(i_src, sigma2)

    # Step 3: weighted blend → gain → clip
    # alpha controls the balance: low α emphasises tight inner glow,
    # high α gives more broad scattering.
    G_bloom = ((1.0 - alpha) * G1 + alpha * G2) * gain
    G_bloom = G_bloom.clip(0, 1)

    # Step 4: composite
    # Inner layer — subtle highlight wrap (biassed SoftLight or Screen)
    G1_rgb = make_glow_rgb(G1, strength, inner_blend)
    I_inner = (blend_softlight(base, G1_rgb) if inner_blend == "softlight"
               else blend_screen(base, G1_rgb))

    # Outer layer — broad scattering via Screen
    G_bloom_rgb = np.dstack([G_bloom] * 3) * strength
    I_final = blend_screen(I_inner, G_bloom_rgb)

    # Keep HDR values — final clip is done after sRGB conversion
    return I_final.clip(0, None)


# ═══════════════════════════════════════════════════════════════
#  Oniric
#
#  Reference: analogous to the Oniric plugin's glow engine.
#  Three-layer Gaussian PSF (Core → Mid → Outer) with optional
#  gamma reshape between blend and gain.
#  The three independent radii + weights give finer control over
#  the scattering profile than the two-layer Fusion approach.
# ═══════════════════════════════════════════════════════════════

def oniric_glow(
    base: np.ndarray,
    T: float = 0.5,
    k: float = 15.0,
    r1: float = 4.0,
    r2: float = 16.0,
    r3: float = 45.0,
    wc: float = 0.25,
    wm: float = 0.35,
    wo: float = 0.4,
    gain: float = 4.0,
    gamma: float = 1.0,
    strength: float = 0.6,
    inner_blend: str = "softlight",
) -> np.ndarray:
    """Oniric — 3-layer Gaussian PSF with optional gamma reshape.

    Parameters
    ----------
    base : (H,W,3) float32   Linear RGB image in [0, ∞).
    T : float                Sigmoid threshold midpoint [0,1].
    k : float                Sigmoid steepness.
    r1, r2, r3 : float       Core / Mid / Outer radii (px).
    wc, wm, wo : float       Core / Mid / Outer weights (auto-normalised).
    gain : float             Multiplier after blur + gamma, before clip.
    gamma : float            Bloom distribution shaper.
                             < 1.0 boosts weak scattering (more diffuse).
                             > 1.0 suppresses weak scattering (more focused).
    strength : float         Blend opacity [0,1].
    inner_blend : str        "softlight" or "screen".

    Returns
    -------
    (H,W,3) float32          Glow-blended linear RGB (may contain HDR > 1.0).
    """
    # Step 1: extract highlights (HDR-safe — no upper clamp)
    lum = luminance(base)
    i_src = np.maximum(sigmoid_threshold(lum, T, k), 0.0)

    # Step 2: three scales of Gaussian blur
    # Core (r1, small)    — tight, preserves highlight detail
    # Mid  (r2, medium)   — transitional scattering
    # Outer (r3, large)   — broad atmospheric diffusion
    Gc = gaussian_blur(i_src, r1)
    Gm = gaussian_blur(i_src, r2)
    Go = gaussian_blur(i_src, r3)

    # Step 3: weighted blend (auto-normalised so weights are relative)
    w_sum = wc + wm + wo
    G_bloom = (wc * Gc + wm * Gm + wo * Go) / w_sum

    # Step 4: optional gamma reshape
    # gamma < 1.0: boosts the faint outer scattering → more diffuse look
    # gamma > 1.0: suppresses faint bloom → glow stays near bright sources
    # gamma = 1.0: no-op (skipped for performance)
    if gamma != 1.0:
        G_bloom = np.power(np.maximum(G_bloom, 0.0), gamma)

    # Step 5: gain + clip
    G_shaped = (G_bloom * gain).clip(0, 1)

    # Step 6: composite
    # Inner layer — Core-only, subtle highlight wrap
    Gc_rgb = make_glow_rgb(Gc, strength, inner_blend)
    I1 = (blend_softlight(base, Gc_rgb) if inner_blend == "softlight"
          else blend_screen(base, Gc_rgb))

    # Outer layer — full shaped bloom via Screen
    G_bloom_rgb = np.dstack([G_shaped] * 3) * strength
    I2 = blend_screen(I1, G_bloom_rgb)

    return I2.clip(0, None)


# ═══════════════════════════════════════════════════════════════
#  Pipeline entry
# ═══════════════════════════════════════════════════════════════

def apply_glow(input_path: str, output_path: str, mode: str = "oniric",
               **kwargs) -> None:
    """Load image, run glow pipeline, save result.

    Parameters
    ----------
    input_path : str     Path to input image (any format PIL can read).
    output_path : str    Path for output image (format inferred from extension).
    mode : str           "oniric" or "fusion".
    **kwargs             Forwarded to fusion_soft_glow() or oniric_glow().
    """
    # Load as 8-bit sRGB, convert to linear float [0,1]
    img = Image.open(input_path).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0
    base_linear = srgb_to_linear(arr)

    # Dispatch to the selected algorithm
    fn = fusion_soft_glow if mode == "fusion" else oniric_glow
    result_linear = fn(base_linear, **kwargs)

    # Convert back: linear → sRGB → 8-bit
    # clip(0,1) handles any HDR overshoot from additive blending
    result_srgb = linear_to_srgb(result_linear.clip(0, 1))
    result_u8 = (result_srgb * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(result_u8).save(output_path)
    print(f"Done → {output_path}")


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(
        description="Soft Glow: Fusion Soft Glow & Oniric implementations"
    )
    p.add_argument("input", help="Path to input image")
    p.add_argument("-o", "--output", default=None,
                   help="Output path (default: <input>_glow.<ext>)")
    p.add_argument("-m", "--mode", choices=("oniric", "fusion"), default="oniric",
                   help="Algorithm: oniric (default) or fusion")

    # ── Shared parameters ──
    g = p.add_argument_group("Shared")
    g.add_argument("-T", "--threshold", type=float, default=0.5,
                   help="Sigmoid midpoint [0-1]; lower = more glow (default: 0.5)")
    g.add_argument("-k", "--steepness", type=float, default=15.0,
                   help="Sigmoid steepness; higher = harder cutoff (default: 15)")
    g.add_argument("-g", "--gain", type=float, default=4.0,
                   help="Gain after blur; higher = brighter glow (default: 4)")
    g.add_argument("-s", "--strength", type=float, default=0.6,
                   help="Blend strength [0-1] (default: 0.6)")
    g.add_argument("--inner-blend", choices=("softlight", "screen"),
                   default="softlight",
                   help="Inner blend: softlight (default) or screen")

    # ── Fusion-specific ──
    gf = p.add_argument_group("Fusion Soft Glow")
    gf.add_argument("--sigma1", type=float, default=3.0,
                    help="Inner sigma px (default: 3)")
    gf.add_argument("--sigma2", type=float, default=22.0,
                    help="Outer sigma px (default: 22)")
    gf.add_argument("--alpha", type=float, default=0.55,
                    help="Layer blend 0=all inner, 1=all outer (default: 0.55)")

    # ── Oniric-specific ──
    go = p.add_argument_group("Oniric")
    go.add_argument("--r1", type=float, default=4.0,
                    help="Core radius px (default: 4)")
    go.add_argument("--r2", type=float, default=16.0,
                    help="Mid radius px (default: 16)")
    go.add_argument("--r3", type=float, default=45.0,
                    help="Outer radius px (default: 45)")
    go.add_argument("--wc", type=float, default=0.25,
                    help="Core weight (default: 0.25)")
    go.add_argument("--wm", type=float, default=0.35,
                    help="Mid weight (default: 0.35)")
    go.add_argument("--wo", type=float, default=0.4,
                    help="Outer weight (default: 0.4)")
    go.add_argument("--gamma", type=float, default=1.0,
                    help="Bloom gamma; <1 boosts weak scatter (default: 1.0)")

    args = p.parse_args()

    # Default output name: <stem>_glow.<ext>
    out = args.output
    if out is None:
        stem = args.input.rsplit(".", 1)
        out = f"{stem[0]}_glow.{stem[1]}" if len(stem) == 2 else f"{args.input}_glow.png"

    # Bundle shared parameters
    kwargs = dict(T=args.threshold, k=args.steepness, gain=args.gain,
                  strength=args.strength, inner_blend=args.inner_blend)

    # Merge mode-specific parameters
    if args.mode == "fusion":
        kwargs.update(sigma1=args.sigma1, sigma2=args.sigma2,
                      alpha=args.alpha)
    else:
        kwargs.update(r1=args.r1, r2=args.r2, r3=args.r3,
                      wc=args.wc, wm=args.wm, wo=args.wo,
                      gamma=args.gamma)

    apply_glow(args.input, out, mode=args.mode, **kwargs)


if __name__ == "__main__":
    main()
