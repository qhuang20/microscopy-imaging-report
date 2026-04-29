"""
Microscope-free imaging pipeline:
  - Load each 3-channel TIFF (DAPI / Phalloidin / Mitotracker)
  - Render composite RGB (blue / green / magenta)
  - Segment nuclei (DAPI -> median -> Otsu -> connected components)
  - Measure phalloidin intensity inside each nucleus
  - Save composite + overlay PNGs + per-cell CSV
  - Build a self-navigable index.html
"""

import base64
import csv
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from PIL import Image, ImageDraw
from skimage import filters, measure, morphology, segmentation

ROOT = Path("/Users/dannyhuang/Downloads/Microscope-Free Imaging Experiments Files")
SRC = ROOT / "demo_images"
OUT = SRC / "output"
OUT.mkdir(exist_ok=True)

PX_PER_UM = 6.93832
UM_PER_PX = 1.0 / PX_PER_UM
MIN_NUCLEUS_PX = 2500  # match Fiji macro

# --------- helpers ----------
def normalize_uint8(img, low_pct=0.5, high_pct=99.5):
    lo, hi = np.percentile(img, (low_pct, high_pct))
    if hi <= lo:
        hi = lo + 1
    out = np.clip((img - lo) / (hi - lo), 0, 1)
    return (out * 255).astype(np.uint8)

def composite_rgb(dapi, phal, mito):
    """DAPI -> blue, phalloidin -> green, mitotracker -> magenta (R+B)."""
    d = normalize_uint8(dapi).astype(np.float32)
    p = normalize_uint8(phal).astype(np.float32)
    m = normalize_uint8(mito).astype(np.float32)

    R = m
    G = p
    B = np.clip(d + m, 0, 255)
    return np.stack([R, G, B], axis=-1).astype(np.uint8)

def segment_nuclei(dapi):
    smooth = filters.median(dapi, morphology.disk(1))
    thr = filters.threshold_otsu(smooth)
    binary = smooth > thr
    binary = morphology.remove_small_objects(binary, MIN_NUCLEUS_PX)
    labels = measure.label(binary)
    labels = segmentation.clear_border(labels)
    return labels

def overlay_outlines(rgb, labels, color=(255, 255, 0)):
    img = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(img)
    for region in measure.regionprops(labels):
        for contour in measure.find_contours(labels == region.label, 0.5):
            pts = [(c, r) for r, c in contour]
            draw.line(pts + [pts[0]], fill=color, width=2)
        cy, cx = region.centroid
        draw.text((cx + 4, cy - 8), f"{region.label}", fill=color)
    return np.array(img)

def per_cell_stats(labels, phalloidin):
    rows = []
    for region in measure.regionprops(labels, intensity_image=phalloidin):
        rows.append({
            "label": int(region.label),
            "area_px": int(region.area),
            "area_um2": region.area * (UM_PER_PX ** 2),
            "mean_phal": float(region.mean_intensity),
            "min_phal": float(region.intensity_min),
            "max_phal": float(region.intensity_max),
            "intden": float(region.mean_intensity * region.area),
            "centroid_x": float(region.centroid[1]),
            "centroid_y": float(region.centroid[0]),
        })
    return rows

# --------- main loop ----------
tif_files = sorted(SRC.glob("demo_*.tif"))
print(f"Found {len(tif_files)} TIFFs")

per_image_summary = []
all_rows = []

for tif in tif_files:
    stem = tif.stem
    print(f"  {tif.name}")
    arr = tifffile.imread(tif)  # shape (3, H, W)
    if arr.ndim != 3 or arr.shape[0] != 3:
        print(f"    skip: unexpected shape {arr.shape}")
        continue
    dapi, phal, mito = arr[0], arr[1], arr[2]

    rgb = composite_rgb(dapi, phal, mito)
    Image.fromarray(rgb).save(OUT / f"{stem}_composite.png")

    labels = segment_nuclei(dapi)
    n_cells = labels.max()
    overlay = overlay_outlines(rgb, labels)
    Image.fromarray(overlay).save(OUT / f"{stem}_overlay.png")

    rows = per_cell_stats(labels, phal)
    for r in rows:
        r["source"] = tif.name
        all_rows.append(r)

    per_image_summary.append({
        "name": tif.name,
        "stem": stem,
        "n_cells": n_cells,
        "mean_phal_avg": np.mean([r["mean_phal"] for r in rows]) if rows else 0.0,
        "total_area_um2": sum(r["area_um2"] for r in rows),
    })

# --------- CSV ----------
csv_path = OUT / "results.csv"
with open(csv_path, "w", newline="") as f:
    if all_rows:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
print(f"Wrote {csv_path} with {len(all_rows)} rows")

# --------- summary chart ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
areas = [r["area_um2"] for r in all_rows]
means = [r["mean_phal"] for r in all_rows]
axes[0].hist(areas, bins=20, color="#4a90e2", edgecolor="white")
axes[0].set_xlabel("Nucleus area (μm²)")
axes[0].set_ylabel("Count")
axes[0].set_title(f"Nuclear area distribution (n={len(all_rows)})")
axes[1].scatter(areas, means, alpha=0.6, color="#e24a90")
axes[1].set_xlabel("Nucleus area (μm²)")
axes[1].set_ylabel("Mean phalloidin intensity (in-nucleus)")
axes[1].set_title("Area vs. phalloidin signal")
fig.tight_layout()
chart_path = OUT / "summary_chart.png"
fig.savefig(chart_path, dpi=120)
plt.close(fig)

# --------- HTML ----------
total_cells = len(all_rows)
overall_mean = np.mean(means) if means else 0.0
overall_area = np.mean(areas) if areas else 0.0

cards = []
for s in per_image_summary:
    cards.append(f"""
    <div class="card">
      <h3>{s['name']}</h3>
      <div class="stats">
        <span>Cells: <b>{s['n_cells']}</b></span>
        <span>Mean phal: <b>{s['mean_phal_avg']:.2f}</b></span>
        <span>Total area: <b>{s['total_area_um2']:.0f} μm²</b></span>
      </div>
      <div class="img-pair">
        <figure>
          <img src="{s['stem']}_composite.png" loading="lazy">
          <figcaption>Composite (DAPI/Phal/Mito)</figcaption>
        </figure>
        <figure>
          <img src="{s['stem']}_overlay.png" loading="lazy">
          <figcaption>Nuclei segmented + labeled</figcaption>
        </figure>
      </div>
    </div>
    """)

table_rows = []
for r in all_rows:
    table_rows.append(
        "<tr>"
        f"<td>{r['source']}</td>"
        f"<td>{r['label']}</td>"
        f"<td>{r['area_px']}</td>"
        f"<td>{r['area_um2']:.1f}</td>"
        f"<td>{r['mean_phal']:.2f}</td>"
        f"<td>{r['min_phal']:.0f}</td>"
        f"<td>{r['max_phal']:.0f}</td>"
        f"<td>{r['intden']:.0f}</td>"
        "</tr>"
    )

html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Microscope-Free Imaging — Auto-analysis Report</title>
<style>
  body {{ font-family: -apple-system, "SF Pro Text", system-ui, sans-serif;
         margin: 0; background: #0f1115; color: #e6e8eb; }}
  header {{ padding: 24px 32px; border-bottom: 1px solid #232830; }}
  h1 {{ margin: 0 0 6px; font-weight: 600; font-size: 22px; }}
  .subtitle {{ color: #8a93a0; font-size: 13px; }}
  .summary {{ display: flex; gap: 32px; padding: 18px 32px;
              background: #161a21; border-bottom: 1px solid #232830;
              font-size: 13px; }}
  .summary div b {{ color: #4a90e2; font-size: 16px; display: block; }}
  main {{ padding: 24px 32px; }}
  .grid {{ display: grid; gap: 28px; }}
  .card {{ background: #161a21; border: 1px solid #232830; border-radius: 8px;
           padding: 16px 18px; }}
  .card h3 {{ margin: 0 0 8px; font-size: 14px; font-weight: 500;
              color: #e6e8eb; font-family: ui-monospace, Menlo, monospace; }}
  .stats {{ display: flex; gap: 18px; font-size: 12px; color: #8a93a0;
            margin-bottom: 12px; }}
  .stats b {{ color: #e6e8eb; font-weight: 600; }}
  .img-pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .img-pair figure {{ margin: 0; }}
  .img-pair img {{ width: 100%; border-radius: 4px; display: block;
                   background: black; }}
  .img-pair figcaption {{ font-size: 11px; color: #8a93a0; margin-top: 4px;
                          text-align: center; }}
  .chart {{ background: #161a21; padding: 16px; border-radius: 8px;
            margin-bottom: 28px; border: 1px solid #232830; }}
  .chart img {{ width: 100%; max-width: 1100px; display: block; margin: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px;
           margin-top: 18px; }}
  th, td {{ padding: 6px 10px; text-align: left;
            border-bottom: 1px solid #232830; }}
  th {{ background: #1a1f27; color: #8a93a0; font-weight: 500;
        position: sticky; top: 0; cursor: pointer; user-select: none; }}
  th:hover {{ color: #e6e8eb; }}
  td:nth-child(1) {{ font-family: ui-monospace, Menlo, monospace; font-size: 11px; }}
  .table-wrap {{ max-height: 480px; overflow-y: auto; background: #161a21;
                 border: 1px solid #232830; border-radius: 8px; padding: 4px 16px; }}
  h2 {{ font-size: 16px; font-weight: 500; margin: 32px 0 12px; }}
</style>
</head>
<body>
<header>
  <h1>Microscope-Free Imaging — Auto-analysis Report</h1>
  <div class="subtitle">DAPI / Phalloidin / Mitotracker · 1104 × 1104 px · 6.94 px/μm
                       · pipeline: median(r=1) → Otsu → label → ≥2500 px → measure ch2</div>
</header>

<div class="summary">
  <div><b>{len(per_image_summary)}</b>images processed</div>
  <div><b>{total_cells}</b>nuclei detected</div>
  <div><b>{overall_area:.0f} μm²</b>avg nuclear area</div>
  <div><b>{overall_mean:.2f}</b>avg phalloidin (in-nucleus, 0-255)</div>
</div>

<main>
  <div class="chart">
    <img src="summary_chart.png" alt="histogram + scatter">
  </div>

  <h2>Per-image gallery</h2>
  <div class="grid">
  {"".join(cards)}
  </div>

  <h2>Per-cell measurements</h2>
  <div class="table-wrap">
  <table id="t">
    <thead><tr>
      <th>Source</th><th>Cell</th><th>Area (px)</th><th>Area (μm²)</th>
      <th>Mean phal</th><th>Min</th><th>Max</th><th>IntDen</th>
    </tr></thead>
    <tbody>
    {"".join(table_rows)}
    </tbody>
  </table>
  </div>
</main>

<script>
  // simple click-to-sort
  document.querySelectorAll('#t th').forEach((th, i) => {{
    th.addEventListener('click', () => {{
      const tbody = th.closest('table').querySelector('tbody');
      const rows = [...tbody.querySelectorAll('tr')];
      const asc = th.dataset.asc !== 'true';
      rows.sort((a, b) => {{
        const av = a.children[i].textContent;
        const bv = b.children[i].textContent;
        const na = parseFloat(av), nb = parseFloat(bv);
        if (!isNaN(na) && !isNaN(nb)) return asc ? na - nb : nb - na;
        return asc ? av.localeCompare(bv) : bv.localeCompare(av);
      }});
      th.dataset.asc = asc;
      rows.forEach(r => tbody.appendChild(r));
    }});
  }});
</script>
</body>
</html>
"""

html_path = OUT / "index.html"
html_path.write_text(html, encoding="utf-8")
print(f"Wrote {html_path}")
print("Done.")
