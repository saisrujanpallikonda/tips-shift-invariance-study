Accuracy (%) on the CIFAR-10 test set; for patches also % of predictions unchanged vs clean.

| Test | MaxPool (circular) | BlurPool LPF-5 (circular) | APS (circular) | TIPS paper design (circular) |
|---|---|---|---|---|
| clean | 89.57 | 92.83 | 91.84 | 91.05 |
| FGSM eps=1/255 | 36.43 | 50.58 | 51.53 | 46.02 |
| FGSM eps=2/255 | 16.61 | 27.28 | 30.03 | 22.51 |
| FGSM eps=4/255 | 7.18 | 12.83 | 16.80 | 9.99 |
| FGSM eps=8/255 | 3.98 | 7.81 | 10.12 | 5.26 |
| PGD-10 eps=2/255 | 1.27 | 4.57 | 4.28 | 3.23 |
| patch 4x4 | 88.44 (95.2 unch.) | 91.41 (96.2 unch.) | 90.74 (95.6 unch.) | 90.12 (96.0 unch.) |
| patch 8x8 | 84.27 (88.7 unch.) | 87.77 (90.9 unch.) | 86.66 (89.6 unch.) | 86.40 (90.4 unch.) |
| patch 12x12 | 77.33 (80.5 unch.) | 79.41 (82.2 unch.) | 79.07 (81.4 unch.) | 78.67 (81.3 unch.) |
| noise sigma=0.04 | 76.30 | 80.57 | 76.25 | 77.25 |
| noise sigma=0.08 | 48.18 | 47.35 | 42.40 | 48.46 |
| blur sigma=1 | 41.28 | 31.06 | 42.20 | 41.18 |
| contrast x0.5 | 83.70 | 88.38 | 86.37 | 85.39 |
| brightness +0.2 | 86.64 | 90.73 | 89.29 | 88.39 |
