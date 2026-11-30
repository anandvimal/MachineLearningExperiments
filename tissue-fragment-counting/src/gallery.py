"""Build a static HTML gallery: real photo vs synthetic samples, with ground-truth mask and baseline
prediction overlays. Open data/gallery/index.html in a browser (no server needed).

    python -m src.gallery --n 24
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.baseline import segment

REAL = Path("third_party/tissue-segmentation-2022")
PALETTE = np.array([[255, 0, 80], [0, 230, 120], [255, 200, 0], [0, 160, 255], [200, 0, 255],
                    [255, 120, 0], [0, 255, 255], [255, 255, 255]], np.uint8)


def overlay(rgb: np.ndarray, inst: np.ndarray) -> Image.Image:
    out = rgb.copy()
    for k in range(1, int(inst.max()) + 1):
        m = inst == k
        out[m] = (0.45 * out[m] + 0.55 * PALETTE[(k - 1) % len(PALETTE)]).astype(np.uint8)
    return Image.fromarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", default="data/gallery")
    args = ap.parse_args()
    root, out = Path(args.data), Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)

    cards = []

    def add(name, rgb, gt_inst, truth, tags):
        pred = segment(rgb)
        n_pred = int(pred.max())
        Image.fromarray(rgb).save(out / "img" / f"{name}.jpg", quality=88)
        overlay(rgb, gt_inst).save(out / "img" / f"{name}_gt.jpg", quality=88)
        overlay(rgb, pred).save(out / "img" / f"{name}_pred.jpg", quality=88)
        cards.append(dict(name=name, truth=truth, pred=n_pred, tags=tags))

    real = np.asarray(Image.open(REAL / "raw.jpeg").convert("RGB"))
    from scipy import ndimage as ndi
    gt_real, n_real = ndi.label(np.asarray(Image.open(REAL / "mask.png")) > 0)
    add("REAL_cassette", real, gt_real, n_real, ["real photo"])

    df = pd.read_csv(root / "labels.csv")
    df = df[df.split == args.split]
    # a spread of counts and every hard condition, not just the first N rows
    picks = pd.concat([
        df[df.n_touching > 0].head(args.n // 4), df[df.pale_present == 1].head(args.n // 4),
        df[df.n_lint > 0].head(args.n // 6), df[df["count"] == 0].head(2),
        df.sample(args.n, random_state=0)]).drop_duplicates("id").head(args.n)
    for r in picks.itertuples():
        rgb = np.asarray(Image.open(root / "images" / args.split / f"{r.id}.jpg").convert("RGB"))
        inst = np.asarray(Image.open(root / "masks" / args.split / f"{r.id}.png"))
        tags = (["touching"] if r.n_touching else []) + (["pale"] if r.pale_present else []) + \
               (["lint"] if r.n_lint else []) + (["empty"] if r.count == 0 else [])
        add(r.id, rgb, inst, int(r.count), tags)

    n_ok = sum(c["truth"] == c["pred"] for c in cards[1:])
    items = []
    for c in cards:
        ok = c["truth"] == c["pred"]
        verdict = "correct" if ok else ("under-count" if c["pred"] < c["truth"] else "over-count")
        tags = "".join(f'<span class="tag">{html.escape(t)}</span>' for t in c["tags"])
        items.append(f"""
<figure class="card {'real' if c['name'].startswith('REAL') else ''}" data-ok="{int(ok)}">
  <img src="img/{c['name']}.jpg" data-base="img/{c['name']}" alt="{c['name']}" loading="lazy">
  <figcaption>
    <b>{html.escape(c['name'])}</b>{tags}<br>
    true <b>{c['truth']}</b> · baseline <b>{c['pred']}</b>
    <span class="verdict {'good' if ok else 'bad'}">{verdict}</span>
  </figcaption>
</figure>""")

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tissue piece counting: real vs synthetic</title>
<style>
  :root {{ color-scheme: light dark; --bg:#f6f6f4; --fg:#1d1d1b; --card:#fff; --mute:#6b6b66; --line:#ddd; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --bg:#161615; --fg:#ececea; --card:#222220; --mute:#9a9a94; --line:#333; }} }}
  body {{ font: 15px/1.45 system-ui, sans-serif; margin: 0; background: var(--bg); color: var(--fg); }}
  header {{ position: sticky; top: 0; background: var(--bg); padding: 14px 24px; border-bottom: 1px solid var(--line); z-index: 1; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  .sub {{ color: var(--mute); margin: 0 0 10px; }}
  .controls button {{ font: inherit; padding: 5px 12px; margin-right: 6px; border-radius: 6px; border: 1px solid var(--line);
                     background: var(--card); color: var(--fg); cursor: pointer; }}
  .controls button[aria-pressed="true"] {{ background: var(--fg); color: var(--bg); }}
  main {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 16px; padding: 20px 24px; }}
  .card {{ margin: 0; background: var(--card); border-radius: 10px; overflow: hidden; border: 1px solid var(--line); }}
  .card.real {{ outline: 3px solid #d4a017; }}
  .card img {{ width: 100%; display: block; aspect-ratio: 600/840; object-fit: cover; cursor: zoom-in; }}
  figcaption {{ padding: 8px 10px 10px; font-size: 13px; }}
  .tag {{ font-size: 11px; margin-left: 6px; padding: 1px 6px; border-radius: 99px; background: var(--line); }}
  .verdict {{ float: right; font-weight: 600; }}
  .good {{ color: #2e8b57; }} .bad {{ color: #d0453a; }}
  dialog {{ border: 0; padding: 0; background: transparent; max-width: 95vw; }}
  dialog img {{ max-height: 92vh; max-width: 95vw; display: block; }}
  dialog::backdrop {{ background: rgb(0 0 0 / .8); }}
</style></head><body>
<header>
  <h1>Tissue piece counting: real photo vs synthetic cassettes</h1>
  <p class="sub">Gold outline = the one real photo. Baseline (colour threshold + connected components):
     real photo {'correct' if cards[0]['truth'] == cards[0]['pred'] else 'wrong'}, synthetic {n_ok}/{len(cards) - 1} exact.
     Click an image to enlarge.</p>
  <div class="controls" role="group" aria-label="Image layer">
    <button data-layer="" aria-pressed="true">Photo</button>
    <button data-layer="_gt" aria-pressed="false">Ground truth pieces</button>
    <button data-layer="_pred" aria-pressed="false">Baseline prediction</button>
    <button id="errs" aria-pressed="false">Only errors</button>
  </div>
</header>
<main>{''.join(items)}</main>
<dialog id="zoom"><img alt=""></dialog>
<script>
  const imgs = document.querySelectorAll('.card img');
  document.querySelectorAll('[data-layer]').forEach(b => b.onclick = () => {{
    document.querySelectorAll('[data-layer]').forEach(x => x.setAttribute('aria-pressed', x === b));
    imgs.forEach(i => i.src = i.dataset.base + b.dataset.layer + '.jpg');
  }});
  const errs = document.getElementById('errs');
  errs.onclick = () => {{
    const on = errs.getAttribute('aria-pressed') !== 'true';
    errs.setAttribute('aria-pressed', on);
    document.querySelectorAll('.card').forEach(c => c.hidden = on && c.dataset.ok === '1' && !c.classList.contains('real'));
  }};
  const dlg = document.getElementById('zoom');
  imgs.forEach(i => i.onclick = () => {{ dlg.querySelector('img').src = i.src; dlg.showModal(); }});
  dlg.onclick = () => dlg.close();
</script>
</body></html>"""
    (out / "index.html").write_text(page)
    print(f"wrote {out / 'index.html'}  ({len(cards)} cards; synthetic exact {n_ok}/{len(cards) - 1})")


if __name__ == "__main__":
    main()
