The MIT-licensed ULightOT class comes from [the authors' repository at commit 16be317](https://github.com/milenagazdieva/LightUnbalancedOptimalTransport/blob/16be317eef00431dd6c118ab5511940199fd5010/src/ulight_ot.py).
For diagonal covariances the local copy skips registration of the unused rotation parametrizations. The full-covariance branch imports GeoTorch on demand. The conditional sampler, mixture densities and partition function are upstream code.

The unused progress-bar import is omitted.
