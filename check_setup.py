"""Verify code and print exact schedules. No camera, acquisition or scoring."""
from hashlib import sha256
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
record = json.loads((root / 'MANIFEST.json').read_text(encoding='utf8'))
if record['method'] != 'v6' or record['solver'] != 'a3b7995d0dac187745a1b9bf32297287f171304a' or record['adapter'] != 'c6630de27c64184a44e5893f9503deef9a3612c1':
    raise SystemExit('Mismatched candidate manifest')
for name, digest in record['files'].items():
    if sha256((root / name).read_bytes()).hexdigest() != digest:
        raise SystemExit('Changed file: '+name)

from tem_twin3.column_oracle.client import ColumnClient
from titanlab.temgym import column_fit as cf
from titanlab.temgym.solve_submission import weighted_acquisition_cost

print('MLM3 2.4 | v6 | local self-check, no camera calls')
hashes = {'v5': ('615e0574fa9a','39241378f831','b0b4dc5d9d3b'),
          'v6': ('615e0574fa9a','06b55d58853c','6653b906f309')}
for i, (n, p) in enumerate(((36,18), (60,33), (88,52))):
    level = 'L'+str(i+1)
    shots = cf.build_schedule(level)
    sig = cf.schedule_sha12(shots)
    cost = sum(weighted_acquisition_cost(cf.EXPOSURE_S, s['binning']) for s in shots)
    if (len(shots) != n or len(cf.TG.level_keys(level)) != p or sig != hashes['v6'][i]
            or not math.isclose(cost, (13.528,25.960,45.299)[i], abs_tol=.0005)):
        raise SystemExit('Unexpected design for '+level)
    print(f'{level}: {p} parameters / {n} frames / {cost:.3f} units before retries / {sig}')
