# Third-party notices

Bozkurt itself is MIT licensed (see `LICENSE`). The following third-party
code is included in this repository under its own license.

## RWKV-LM (Apache-2.0)

- Source: https://github.com/BlinkDL/RWKV-LM
- Copyright: BlinkDL and the RWKV-LM contributors
- License: Apache License, Version 2.0

Derived work:

- `native/cuda/engine/src/bozkurt_wkv7.cu` - port of the WKV-7 recurrence
  from `RWKV-v7/train_temp/cuda/rwkv7_clampw.cu`, modified by the Bozkurt
  project (see the file header for the list of changes).

The full Apache-2.0 license text is distributed with the code at
`native/cuda/engine/licenses/APACHE-2.0.txt`. Upstream has no NOTICE file, so
none is reproduced here; if upstream adds one, its text must be carried along
with redistributions.

No code from `BlinkDL/RWKV-CUDA` is included: that repository has no license
file and is therefore "all rights reserved". It was only read as a behaviour
reference for state passing.
