# PROBA-V dataset notes

## Source verification

The requested URL `https://zenodo.org/records/10095086` resolves to a concept record whose latest version is a beetle illustration, not PROBA-V. The official ESA Kelvins PROBA-V Super-Resolution dataset is [Zenodo 6327426](https://zenodo.org/records/6327426), DOI `10.5281/zenodo.6327426`. Zenodo API metadata checked 2026-11-23 lists one archive: `probav_data.zip`, 708,416,603 bytes, `md5:7101101c7c91eeb5979d472861c1b784`. These values are pinned by the downloader and checked before extraction.

The ESA Kelvins dataset documentation describes `train/NIR` and `train/RED` plus held-out test partitions. Each training scene directory contains `HR.png` and `SM.png`, with `LRXXX.png` observations and matching `QMXXX.png` maps. PNGs use 16-bit storage; nominal documentation describes 14-bit imagery. Task 003 measured clear-pixel values above 16383, so the code preserves full uint16 values, reports the discrepancy, and does not clip them. LR is 128×128 and HR is 384×384. A value of 1 in a status/quality mask means clear. Dataset contents are multi-observation super-resolution; LR observations are not pre-registered and may have sub-pixel shifts. This code checks expected shape scaling and file pairing, not content registration.

References: [ESA Kelvins dataset details](https://kelvins.esa.int/proba-v-super-resolution/data/), [Zenodo record](https://zenodo.org/records/6327426).

## Local layout expected

```text
data/raw/probav/
  train/NIR/imgset0000/{HR.png,SM.png,LRxxx.png,QMxxx.png}
  test/NIR/imgsetXXXX/{SM.png,LRxxx.png,QMxxx.png}
```

The extraction utility preserves the archive tree. Subset preparation copies selected training scenes to `data/processed/.../train/NIR` and `validation/NIR`. Original source files remain untouched.

## NoData and masks

The supplied status maps are the validity source for this dataset. Clear pixels are exactly value 1. Evaluation intersects the HR status mask with the selected LR quality mask enlarged by nearest-neighbor interpolation, and ignores non-finite values. It does not infer validity from zero-valued imagery or rewrite input pixels. Dataset inspection reports image dimensions, mask dimensions and unexpected non-finite values. Actual content shifts are not checked by this shape-level inspection.
