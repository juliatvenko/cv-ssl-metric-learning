| Method | Setting | val mAP@R ep 5 | ep 20 | ep 100 | val R@1 ep 100 | Probe acc ep 100 | Backbone eff. rank | Projector std / healthy |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |
| ImageNet (B2) | no SSL | | | 0.437 | 0.879 | 0.721 | 327 | |
| simclr | lr 1e-4 | 0.277 | 0.238 | 0.253 | 0.694 | 0.539 | 273 | 0.98 |
| simclr | lr 1e-5 | 0.363 | 0.301 | 0.273 | 0.755 | 0.621 | 308 | 0.97 |
| simclr | lr 1e-5, frozen BN | 0.309 | 0.249 | 0.247 | 0.720 | 0.592 | 293 | 0.97 |
| simclr | lr 1e-5, frozen BN, crop+flip only | 0.298 | 0.216 | 0.185 | 0.621 | 0.575 | 280 | 0.99 |
| vicreg | lr 1e-4 | 0.295 | 0.276 | 0.311 | 0.731 | 0.553 | 284 | 0.99 |
| vicreg | lr 1e-5 | 0.363 | 0.317 | 0.310 | 0.779 | 0.632 | 313 | 0.99 |
| vicreg | lr 1e-5, frozen BN | 0.310 | 0.272 | 0.279 | 0.749 | 0.608 | 308 | 0.99 |
| vicreg | lr 1e-5, frozen BN, crop+flip only | 0.318 | 0.264 | 0.231 | 0.682 | 0.613 | 295 | 0.99 |
