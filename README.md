# Microscope-Free Imaging — Auto-analysis Report

Automated nuclei segmentation and per-cell phalloidin intensity measurement
across 15 fields of three-color fluorescence microscopy images.

**[→ View the live report](https://qhuang20.github.io/microscopy-imaging-report/)**

## What's here

- `index.html` + companion PNGs — interactive report (composites, segmentation
  overlays, per-cell statistics, sortable table)
- `results.csv` — 37 nuclei × 8 metrics (area, mean/min/max phalloidin
  intensity, integrated density, centroid, source image)
- `summary_chart.png` — area distribution + area-vs-intensity scatter
- `analysis/process_all.py` — Python pipeline (numpy + scikit-image + PIL +
  matplotlib)
- `analysis/batch_ex2.ijm` — equivalent ImageJ macro for headless Fiji

## Pipeline

```
3-channel TIFF (DAPI / Phalloidin / Mitotracker, 1104×1104, 8-bit, 6.94 px/μm)
    │
    ├─ Composite RGB:  blue=DAPI · green=phalloidin · magenta=mitotracker
    │
    └─ DAPI ──► median(r=1) ──► Otsu threshold ──► connected components
                                    │
                                    └─ filter ≥2500 px, exclude edge-touching
                                            │
                                            └─ measure phalloidin (ch2)
                                                inside each nuclear mask
```

## Source data

Demo images and exercise macros are from the
[ABIF (Advanced BioImaging Facility, U. Toronto) Fiji macros workshop](https://abif.med.utoronto.ca/).
Original files: 15 multipoint TIFFs converted from Zeiss `.czi` format.
