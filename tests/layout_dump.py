"""Print the Python layout of an image as JSON (blocks, lines, pieces with crop sizes)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import cv2
from sikadeer_flash import segment as S
img = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
blocks, crops = S.layout(img)
k = iter(range(10**6))
joined = S.join_blocks([dict(b, lines=[dict(l, text=f"L{next(k)}") for l in b["lines"]]) for b in blocks])
print(json.dumps(dict(blocks=[dict(bbox=[int(v) for v in b["bbox"]], lines=[dict(bbox=[int(v) for v in l["bbox"]], vertical=bool(l["vertical"]), dots=int(l["dots"]), pieces=[[s, int(k)] for s, k in l["pieces"]]) for l in b["lines"]]) for b in blocks],
                      crops=[[int(c.shape[1]), int(c.shape[0]), bool(v)] for c, v in crops], joined=joined)))
