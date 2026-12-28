"""Run with python demo.py. Only NumPy and the adjacent sample.npz are needed."""
from pathlib import Path
import numpy as np


def brightness(image):
    """Initial b in Section 3.1, for one calibrated image [rows, cols, bands]."""
    x = np.asarray(image, dtype=np.float32)
    if x.ndim != 3 or x.shape[-1] < 8 or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Expected finite nonnegative spectra with at least eight bands")
    weights = np.zeros((x.shape[-1], 8), dtype=np.float32)
    for j, group in enumerate(np.array_split(np.arange(x.shape[-1]), 8)):
        weights[group, j] = 1 / len(group)
    groups = np.einsum('hwc,cg->hwg', x, weights)
    intensity = groups.mean(axis=-1)
    if np.quantile(intensity, .95) > 1.6:
        groups /= np.quantile(intensity, .90, axis=0).clip(.1)[None, :, None]
        intensity = groups.mean(axis=-1)
    low, high = np.quantile(intensity, [.10, .75]).astype(np.float32)
    high = np.float32(np.clip(high, .35, 1.65))
    contrast = np.float32(np.clip(1 - low / high, .22, .91))
    return ((1 - intensity / high) / contrast).clip(-.55, 1.55)


def fcls(image, background, target):
    """Constrained projection onto the spectral segment from background to target."""
    delta = target - background
    norm2 = np.sum(delta**2)
    if norm2 <= 0:
        raise ValueError("The endmembers must differ")
    return (np.sum((image - background) * delta, axis=-1) / norm2).clip(0, 1)


def score(cover, maps, reverse=True):
    """Score both directions separately, then average. Input frame order 0L,0R,1L,1R."""
    a0, a1 = np.asarray(cover, dtype=float)
    maps = np.asarray(maps, dtype=float)
    if maps.ndim == 3:
        maps = maps[None]
    if maps.ndim != 4 or maps.shape[1:] != (4, *a0.shape) or not np.isfinite(maps).all():
        raise ValueError("Expected finite maps [fits, 4, rows, columns] or [4, rows, columns]")
    loss = 100 * (a0 - a1)
    if (loss < 0).any():
        raise ValueError("This evaluation assumes burial only")
    changed = loss > 0
    mixed = (a0 >= .10) & (a0 <= .90)

    def touches(mask):
        return np.lib.stride_tricks.sliding_window_view(np.pad(mask, 1), (3, 3)).any((-2,-1))

    inner = changed & touches(~changed)
    outer = ~changed & touches(changed)
    post = maps[:, 2:]
    estimate = 100 * (maps[:, :2] - (post[:, ::-1] if reverse else post))
    error = estimate - loss

    def mean_on(x, mask):
        return x[..., mask].mean() if mask.any() else np.nan

    # Both signed contributions use the full image as denominator.
    p_error = (error * changed).mean(axis=(-2, -1))
    q = (error * ~changed).mean(axis=(-2, -1))
    net = error.mean(axis=(-2, -1))
    np.testing.assert_allclose(net, p_error + q, atol=1e-10)
    return dict(mixed=mean_on(abs(error), mixed), inner=mean_on(abs(error), inner),
                outer=mean_on(abs(error), outer), region=abs(net).mean(),
                P_minus_D=p_error.mean(), Q=q.mean(),
                false_loss=mean_on(estimate.clip(0), outer),
                false_gain=mean_on((-estimate).clip(0), outer))


def optics(data):
    """Verify the decomposition on clean spectra, then pool the archived terms."""
    weighted, uniform = data['clean'].transpose(1, 0, 2, 3, 4)
    dy = weighted[:, 0] - weighted[:, 1]
    du = uniform[:, 0] - uniform[:, 1]
    dc = dy - du
    terms = np.array([dy**2, du**2, 2*du*dc, dc**2]).mean(axis=(-2,-1)).T
    records = data['optics']
    np.testing.assert_allclose(terms, records[0, :, 11], rtol=0, atol=1e-12)
    y, u, cross, square = np.moveaxis(records, -1, 0)
    np.testing.assert_allclose(y-u, cross+square, atol=1e-12)
    # Pool before dividing. Each bed has its own uniform control.
    scale = 100 / u.sum(axis=-1)
    change = (y - u).sum(axis=-1) * scale
    flips = ((y[:, 0] > u[:, 0]) & (y[:, 1] < u[:, 1])).sum(-1)
    n = y.shape[-1]
    print("Fig. 1c | Change in spectral MSE relative to uniform weighting")
    print(f"{'Pixel selection':<22}{'Original':>11}{'Raised':>11}{'Reversals':>13}")
    for label, (original, raised), count in zip(('Mixed after burial', 'Mixed initially'), change, flips):
        fraction = f"{count}/{n}"
        print(f"{label:<22}{original:>+10.2f}%{raised:>+10.2f}%{fraction:>13}")

    # Use the same pixels at both heights, selected by their cover after burial.
    cross_pct = cross[0].sum(axis=-1) * scale[0]
    square_pct = square[0].sum(axis=-1) * scale[0]
    np.testing.assert_allclose(cross_pct + square_pct, change[0], rtol=0, atol=1e-10)
    switches = np.count_nonzero((cross[0, 0] > 0) & (cross[0, 1] < 0))
    ratio = square[0, 1].sum() / square[0, 0].sum()
    print("\nSec. 4.4 | Pixels mixed after burial (% of uniform MSE)")
    print(f"{'Seabed':<14}{'Cross term':>14}{'Squared term':>16}{'MSE change':>14}")
    for bed, c, s, total in zip(('Original', 'Raised'), cross_pct, square_pct, change[0]):
        print(f"{bed:<14}{c:>+13.3f}%{s:>+15.3f}%{total:>+13.3f}%")
    print(f"Cross term changed from positive to negative in {switches}/{n} pairs.")
    print(f"Raw squared term (raised / original): {ratio:.2f}x")


def ablation(data):
    """Compare the two training objectives on paired replication surfaces."""
    # Use the saved surface scores, not the separate 24 example quartets.
    errors = np.concatenate((data['controlled_mixed'][..., None], data['controlled']), axis=-1)
    stronger, dsu = errors[:, 0], errors[:, 1]
    gains = stronger - dsu
    print(f"\nTable 4 | Controlled cover loss MAE on {len(errors)} replication surfaces (pp)")
    print(f"{'Method':<23}{'Mixed':>11}{'Outer':>11}{'Inner':>11}")
    for label, values in [('Stronger', stronger), ('DSU-ACR', dsu), ('MAE reduction', gains)]:
        print(f"{label:<23}" + ''.join(f"{x:11.3f}" for x in values.mean(axis=0)))
    counts = (gains > 0).sum(axis=0)
    fractions = [f"{count}/{len(errors)}" for count in counts]
    print(f"{'Lower MAE with DSU-ACR':<23}" + ''.join(f"{x:>11}" for x in fractions))


def main():
    with np.load(Path(__file__).with_name('sample.npz'), allow_pickle=False) as data:
        optics(data)
        ablation(data)
        library, truth, saved = data['library'], data['cover'], data['prediction']
        scores = {'FCLS': [], 'Brightness': [], 'DSU-ACR (saved)': []}
        for raw, cover, predictions in zip(data['hsi'], truth, saved):
            images = raw * .001
            scores['FCLS'].append(score(cover, fcls(images, *library)))
            initial = np.stack([brightness(image) for image in images])
            scores['Brightness'].append(score(cover, initial.clip(0, 1)))
            scores['DSU-ACR (saved)'].append(score(cover, predictions))
    print("\nSample only | Power reversal, 24 cases on 3 layouts (pp)")
    print("                           Mean absolute error             Signed terms")
    fields = ('mixed', 'outer', 'inner', 'region', 'P_minus_D', 'Q')
    labels = ('Mixed', 'Outer', 'Inner', 'Regional', 'P - D', 'Q')
    print(f"{'Method':16}" + ''.join(f"{k:>10}" for k in labels))
    for name, rows in scores.items():
        print(f"{name:16}" + ''.join(f"{np.mean([r[k] for r in rows]):10.3f}" for k in fields))


if __name__ == '__main__':
    main()
