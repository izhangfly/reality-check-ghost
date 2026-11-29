---
license: other
license_name: kestrel-agpl-3.0-and-meta-sam
license_link: LICENSES.md
tags:
- robotics
- image-segmentation
---
# Reality Check Kestrel + SAM 3 candidate weights

This snapshot combines the Kestrel perception assets pinned at `3e3a6a16897a97358aead6435c6479c4eb0330db` with Meta SAM 3 image-detector assets. The benchmark evaluates SAM 3 as an optional wrist-view refinement for flat washers in the Reality Check tabletop simulator.

Mount the downloaded snapshot at `/weights`. `perception/` contains the existing detector, cell and class metadata, part-state network and seat verifier. `sam3/` contains the image detector in FP16, its configuration and its processor and tokenizer assets. The separately distributed policy package controls whether it uses the SAM 3 component.

Kestrel weights and notices come from the pinned [Kestrel snapshot](https://huggingface.co/tng4480/kestrel-loop/tree/3e3a6a16897a97358aead6435c6479c4eb0330db). The original [model card](upstream/kestrel-loop-README.md) and [Kestrel notices](NOTICE.md) describe the Kestrel portion of this snapshot.

This work uses Meta SAM 3. The included detector derives from [Meta SAM 3](https://huggingface.co/facebook/sam3/tree/3c879f39826c281e95690f02c7821c4de09afae7). Its [notice](sam3/NOTICE.md) identifies the original checkpoint, the FP16 conversion and the exact derivative digest. [License terms](LICENSES.md) and the [file manifest](MANIFEST.json) cover this combined snapshot.
