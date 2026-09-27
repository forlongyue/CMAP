"""Static checks only: no training, downloads, or data access."""
from pathlib import Path
import ast, csv

root=Path(__file__).resolve().parents[1]
for name in ['cmap/models/main.py','cmap/scoring/tsfm_extract.py','cmap/scoring/rescore_backbone.py','cmap/paper_config.py',
             'docs/datasets_archived.md','THIRD_PARTY_NOTICES.md','requirements.txt']:
    assert (root/name).is_file(),name
files=list(root.rglob('*.py'))
for p in files: ast.parse(p.read_text(encoding='utf-8-sig'))
with (root/'reference_results/shift_router_ablation_results.csv').open(encoding='utf-8-sig') as f:
    rows=[r for r in csv.DictReader(f) if r['method']=='relative_joint_margin']
assert len(rows)==7
macro=sum(float(r['f1']) for r in rows)/7
assert round(macro*100,2)==49.09,(macro,rows)
assert not list(root.rglob('*.pkl'))
assert not list(root.rglob('*.pt'))
print(f'PASS: {len(files)} Python files parse; 7 archived rows; macro F1={macro*100:.4f}%.')
print('Static checks only. Training, imports, full reproduction and legal review are NOT certified.')
