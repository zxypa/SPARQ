import json
from pathlib import Path
BURN_IN = 200


WMULT = 20.0


ALPHA = 0.1


LEVELS13 = (0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50,
            0.75, 0.90, 0.95, 0.98, 0.99, 0.995)


MODEL = dict(d=9, gamma=0.5, tail_mode="loss", aci=0.01, ridge=1e-3,
             l2=1e-6, iters=300, max_rows=60000)


SCENARIOS = json.loads((Path(__file__).resolve().parents[1] / 'configs/scenarios.json').read_text())
def scenario_spec(eid):
    return SCENARIOS[eid]
