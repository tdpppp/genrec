# TIGER Semantic ID Collision Analysis

- Split: `beauty`
- RQ-VAE checkpoint: `out/tiger/amazon/beauty/rqvae/checkpoint_epoch_4999.pt`
- Total items: 12101
- Unique semantic IDs: 11342
- Collision rate `(N-U)/N`: 0.062722
- Collision groups: 574
- Affected items: 1333
- Maximum group size: 27
- Item row mapping safe: True

## Target exposure

| Split | Samples | Collision samples | Exposure | Unique targets | Colliding unique targets |
|---|---:|---:|---:|---:|---:|
| train | 131413 | 15841 | 0.120544 | 12042 | 1327 |
| valid | 22363 | 2616 | 0.116979 | 8351 | 966 |
| test | 22363 | 2302 | 0.102938 | 7978 | 887 |
