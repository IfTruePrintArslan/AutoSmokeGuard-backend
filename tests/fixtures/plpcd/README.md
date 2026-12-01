# P-LPCD label fixtures

`lp_0001.txt`, `lp_0011.txt` and `lp_0026.txt` are copied unchanged from
`P-LPCD/PR-LPCD/labels/` of "Punjab Pakistan Synthetic and Real License Plate
Character Datasets (P-LPCD)" v1.0.0 (Mohamed Rafi, Mohamed Buhary, Ishaq Khan;
Zenodo, doi:10.5281/zenodo.17182320; CC BY 4.0 on Zenodo, CC BY-NC 4.0 in the
dataset README). Labels only — the photos are never committed.

One YOLO box per line: class (0–25 = A–Z, 26–35 = 0–9, 36 = the word
"PUNJAB") and the normalised centre/size. Each was checked by eye against its
photo; the expected texts and image sizes are in `tests/test_plates_eval.py`
(`HAND_CHECKED`).
