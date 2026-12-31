# M1 autoencoder anomaly scores

The autoencoder learns background sound from windows with the nearest vessel beyond 3 km.
Each fold uses eight training days, the next day for calibration and a separate test day.
A window is flagged when its reconstruction error exceeds the 99th percentile of the
validation background. The error averages the 13 channels with the largest mean squared
errors across frequency bands.

![Distribution of background and vessel anomaly scores](anomaly.png)

| Test day | Error cutoff | Background flags | Rate | Vessel flags | Rate |
|---|---:|---:|---:|---:|---:|
| 2023-06-16 | 0.7999 | 56 / 1,969 | 2.84% | 1,620 / 5,929 | 27.32% |
| 2023-06-17 | 0.3778 | 89 / 2,387 | 3.73% | 2,217 / 6,229 | 35.59% |
| 2023-06-18 | 0.4045 | 18 / 2,140 | 0.84% | 1,446 / 6,476 | 22.33% |
| 2023-06-19 | 0.3209 | 31 / 2,779 | 1.12% | 1,210 / 5,837 | 20.73% |
| 2023-06-20 | 0.3405 | 4 / 1,625 | 0.25% | 1,618 / 6,991 | 23.14% |
| 2023-06-21 | 0.3492 | 41 / 2,761 | 1.48% | 1,297 / 4,816 | 26.93% |
| 2023-06-22 | 0.3609 | 2 / 456 | 0.44% | 662 / 2,008 | 32.97% |
| 2023-06-23 | 0.3508 | 1 / 1,800 | 0.06% | 1,449 / 6,816 | 21.26% |
| 2023-06-24 | 0.3419 | 49 / 2,022 | 2.42% | 1,853 / 6,594 | 28.10% |
| 2023-06-25 | 8.9117 | 0 / 2,081 | 0.00% | 0 / 3,055 | 0.00% |
| Pooled | — | 291 / 20,020 | 1.45% | 13,372 / 54,751 | 24.42% |

On 2023-06-25, no window exceeded the cutoff of 8.9117 calibrated on background from 2023-06-16. This fold shows how the choice of calibration day can affect sensitivity.

The rates describe unusual sound relative to background. Vessel flags alone cannot
identify anchor drag. The [synthetic drag check](https://github.com/hedesiustefan/CableGuard/issues/21)
requires the scenario injector and will be reported separately.

[Training instructions](../../training/README.md) · [Fold results](m1_autoencoder.json)

Python 3.11.18, PyTorch 2.16.0+cpu, NumPy 2.4.6, pandas 3.1.2, device CPU, CUDA None
