# DSU-ACR · Deep-sea hyperspectral unmixing

How does uneven illumination affect estimates of exposed nodule area after sediment settles? This small example runs on a CPU with Python 3.10+ and NumPy 1.24+. Keep the three files together and run

~~~sh
python demo.py
~~~

The script computes two-endmember FCLS and the brightness initialization from the spectra. It reads saved DSU-ACR maps. This release omits model weights, training, learned correction and the full simulator.

## What to check

- **Fig. 1c.** On pixels still mixed after burial, changing source power increases spectral MSE by 1.99% on the original bed and reduces it by 14.05% on the raised bed, relative to uniform weighting. Both heights use the same material mask. One condition includes clean spectra. All 192 comparisons use archived MSE components.
- **Table 4.** On 24 replication surfaces, the controlled MAE reductions relative to Stronger are 0.172 pp outside and 0.171 pp inside the deposit. These are paired differences from saved scores.
- **Sample comparison.** The 24 cases below share three layouts and are separate from the paper tables. Each observation is estimated independently. Errors are calculated before averaging over directions and fits. Positive loss means less exposed area. All errors use percentage points (pp).

## Using sample.npz

~~~python
import numpy as np
from demo import brightness, fcls, score

with np.load("sample.npz", allow_pickle=False) as data:
    x = data["hsi"][0] * 0.001
    maps = fcls(x, *data["library"])
    print(score(data["cover"][0], maps, reverse=False))
~~~

| Field | Meaning |
|---|---|
| case, hsi, wavelength_nm | IDs and 24 simulated quartets. Each has four 34 × 65 images in order 0L, 0R, 1L, 1R with 83 bands. Multiply by 0.001 for relative signal. |
| cover, prediction | True area fractions at visits 0 and 1. Predictions have three fits per case, each in quartet order. |
| library | Fixed background and target spectra for FCLS. Brightness returns the intermediate estimate. The standalone baseline clips it to [0, 1]. |
| clean, clean_cover | Noiseless spectra from 189 mixed pixels and their common cover. Axes are bed, weighting (spatial, uniform), power setting (L, R), pixel and band. |
| optics | Mask selection (remaining, initial), bed (original, raised), 192 conditions, four terms (weighted MSE, uniform MSE, cross term, squared redistribution). The clean example is condition 11, counting from zero. |
| controlled | 24 surfaces × two methods (Stronger, DSU-ACR) × two edges (outer, inner). |

Case IDs encode layout, contrast (weak or strong), relief (low or high) and source 1 power share under L (65% or 85%). R swaps the shares. The two sources have matching spectra at 0.85 m. The optical records vary layout, relief, source height, power split and source spectra in that order, with the last factor varying fastest.

Use your own four registered abundance maps in **score**. The inner and outer edges use eight neighbors. Mixed pixels have initial cover from 10% to 90%. The signed contributions from buried pixels (P − D) and unchanged pixels (Q) sum to regional bias. Regional MAE takes the absolute value before averaging.

Spectral inputs were informed by [Men's tank measurements](https://doi.org/10.6084/m9.figshare.27981122) and [SO242 survey data](https://doi.org/10.1594/PANGAEA.874408). All released scenes are simulated. The baseline uses [fully constrained least squares](https://doi.org/10.1109/36.911111).
