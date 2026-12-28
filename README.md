# DSU-ACR · Deep-sea hyperspectral unmixing

Can a change in illumination look like a loss of exposed nodule area? This CPU demo uses simulated repeat surveys to examine how sediment height and source power affect the measured spectra and estimates of cover loss.

Keep the three files together. With Python 3.10+ and NumPy 1.24+ installed, run

~~~sh
python demo.py
~~~

The script computes two unmixing baselines from the spectra and evaluates saved DSU-ACR predictions. No downloads or GPU are required. Training code, model weights, the learned correction and the full simulator are outside this release.

## What the demo checks

### 1. Why the spectral response reverses · Fig. 1c and Section 4.4

We keep the exposed material mask fixed, raise the sediment surface and compare the same two power settings at each height. For pixels still mixed after burial, uneven illumination increases the mean squared spectral difference (MSE) by **1.99%** on the original bed and reduces it by **14.05%** on the raised bed, relative to uniform weighting.

The cross term measures whether the position of the materials reinforces or offsets the spectral difference under uniform weighting. It switches from positive to negative in **192 of 192** paired conditions. On the raised bed, it more than offsets the positive squared term.

The script verifies this decomposition on one set of noiseless spectra. It then pools the archived terms across conditions and expresses them as percentages of the uniform MSE for each bed. The **7.43×** ratio compares the squared terms before this scaling.

### 2. What abundance consistency adds · Table 4

The controlled comparison uses saved errors for **24 replication surfaces** under weak contrast. Stronger increases the existing stability penalties to match the total penalty weight of DSU-ACR. DSU-ACR adds abundance consistency at unchanged pixels across visits with matched source settings.

| Cover loss MAE in percentage points | Initially mixed | Outer edge | Inner edge |
|---|---:|---:|---:|
| Stronger | 6.081 | 2.510 | 10.092 |
| DSU-ACR | 5.753 | 2.338 | 9.920 |
| Mean reduction | 0.328 | 0.172 | 0.171 |

The script subtracts the paired scores **before rounding** and counts surfaces with lower error. The outer edge retains its cover. The inner edge loses cover to burial.

### 3. Compare abundance maps on the sample scenes

The last block evaluates **24 cases on three layouts** under reversed source power. These examples are separate from the Table 4 comparison. The script computes fully constrained least squares (FCLS) and a brightness estimate for each image, then scores them alongside saved DSU-ACR maps. Positive loss means less exposed area on return.

To score your own maps, replace the FCLS output below with four registered abundance maps in the same order. Set **reverse=False** to compare visits at matched power settings.

~~~python
import numpy as np
from demo import fcls, score

with np.load("sample.npz", allow_pickle=False) as data:
    images = data["hsi"][0] * 0.001
    maps = fcls(images, *data["library"])
    print(score(data["cover"][0], maps, reverse=True))
~~~

## Data guide

| Field | Contents |
|---|---|
| case, hsi, wavelength_nm | Case IDs, spectra and 83 wavelengths. Each case contains four 34 × 65 images in order 0L, 0R, 1L, 1R. Multiply hsi by 0.001 for relative signal. |
| cover, prediction | True area fractions at visits 0 and 1, and predictions from three fits per case in the same four-image order. |
| library | Background and target spectra for FCLS. The brightness baseline clips its initial estimate to [0, 1]. |
| clean, clean_cover | Noiseless spectra and common cover for 189 pixels. Spectral axes are bed, weighting (spatial, uniform), power setting (L, R), pixel and band. |
| optics | Pixel selection (mixed after burial, mixed initially), bed (original, raised), 192 conditions, four terms (weighted MSE, uniform MSE, cross term, squared term). The noiseless example is condition 11, counting from zero. |
| controlled_mixed | MAE for initially mixed pixels, with 24 surfaces × two methods (Stronger, DSU-ACR). |
| controlled | Edge MAE in the same surface and method order, with a final axis for outer and inner edges. |

Case IDs encode layout, contrast, relief and the percentage of power supplied by source 1 under L. R swaps the shares. The sample scenes use matching source spectra at 0.85 m. In the optical records, conditions vary by layout, relief, source height, power split and source spectra, with the last factor varying fastest.

Mixed pixels have 10% to 90% cover at the indicated visit. Edge membership uses eight neighbors. The scoring function computes errors before averaging over directions and fits. Signed contributions from buried pixels (P − D) and unchanged pixels (Q) sum to regional bias. Regional MAE uses the absolute regional error for each direction and fit.

All released scenes are simulated. Spectral inputs draw on [Men's tank measurements](https://doi.org/10.6084/m9.figshare.27981122) and [SO242 survey data](https://doi.org/10.1594/PANGAEA.874408). The linear baseline uses [fully constrained least squares](https://doi.org/10.1109/36.911111).
