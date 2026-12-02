import argparse
import json
import os
from pathlib import Path
import torch
from models.config import SCENARIOS
from models.states import prepare_shared, fit_state
from models.evaluation import _make_stage_ctx, _metrics_pass

def main():
    parser = argparse.ArgumentParser(description='Evaluate SPARQ on the ResCP benchmark.')
    parser.add_argument('--rescp-root', type=Path, required=True)
    parser.add_argument('--scenario', choices=['all', *SCENARIOS], default='all')
    parser.add_argument('--stage', choices=['dev', 'confirm', 'test'], default='test')
    parser.add_argument('--method', choices=['all','SPARQ','Full-QR','PCA-QR'], default='all')
    args = parser.parse_args()
    os.environ['RESCP_ROOT'] = str(args.rescp_root.resolve())
    from models.data import build_range
    torch.set_num_threads(4)
    for eid in (SCENARIOS if args.scenario == 'all' else [args.scenario]):
        full = build_range(eid, 11111, 'test', need_H=False)
        data = prepare_shared(full, eid)
        ctx = _make_stage_ctx(full, eid, args.stage)
        for label, mode in [('Full-QR','full'),('PCA-QR','pca'),('SPARQ','spectral')]:
            if args.method in ('all', label):
                result = _metrics_pass(fit_state(data, mode), ctx)
                print(json.dumps(dict(scenario=eid, method=label, stage=args.stage,
                      **{k: result[k] for k in ('coverage','pi_width','winkler','n')})), flush=True)

if __name__ == '__main__':
    main()
