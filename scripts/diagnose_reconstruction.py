"""Reproducible, read-only analysis of our private validation caches."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_reconstruction import CACHE, CACHE_VERSION, save_json, code_hashes
from ml.reconstruction_diagnostics import diagnose_event
from ml.track_decoder import select_variant
from utils.trackml_reader import file_sha256


def validation_cache(state, eid, sectors, digest):
    if state['roles'].get(eid) not in {'calibration', 'validation'}:
        raise ValueError('Diagnóstico aceita somente calibração/validação; teste está excluído.')
    identity = json.dumps([CACHE_VERSION, state['split_id'], eid, sectors, digest, state['file_versions'][eid]])
    path = CACHE / (hashlib.sha256(identity.encode()).hexdigest()[:24] + '.pkl')
    if not path.exists():
        raise FileNotFoundError(f'Gere primeiro o cache de validação: {eid}, {sectors} setores.')
    with path.open('rb') as stream:
        data = pickle.load(stream)
    if any(str(g['event_id']) != eid or g.get('truth_candidates_forced') for g in data['graphs']):
        raise ValueError('Cache incompatível com inferência sem truth.')
    return data, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--events', type=int, default=6)
    args = parser.parse_args()
    if args.events < 1:
        parser.error('--events precisa ser positivo.')
    policy = json.loads((ROOT / 'models/reconstruction_policy.json').read_text(encoding='utf-8'))
    state = json.loads((ROOT / 'data/trackml_library.json').read_text(encoding='utf-8'))
    digest = file_sha256(str(ROOT / 'models/session/trackml_edge_gnn_session.pt'))
    if digest != policy['model_sha256'] or code_hashes() != policy['code_sha256']:
        raise ValueError('Preserve a referência congelada antes de executar este diagnóstico.')
    source = ROOT / policy['validation_report']
    validation = json.loads(source.read_text(encoding='utf-8'))
    if file_sha256(str(source)) != policy['validation_report_sha256'] or validation['split_id'] != state['split_id']:
        raise ValueError('Relatório/divisão diferente da referência congelada.')
    rows = []
    for eid in policy['validation_events'][:args.events]:
        data, cache = validation_cache(state, eid, validation['sectors_per_event'], digest)
        selected, _ = select_variant(data['pools']['legacy'], policy['variant'])
        row = diagnose_event(data['truth'], data['graphs'], data['probabilities'], validation['threshold'],
                             data['pools']['legacy'], selected)
        rows.append(dict(event_id=eid, cache_sha256=file_sha256(str(cache)), **row))
        print(json.dumps(dict(event_id=eid, potentials=[row[k] for k in ('eligible_particles', 'hit_union_potential',
              'single_sector_potential', 'pure_graph_connectivity_potential', 'strict_neural_connectivity_potential',
              'structural_connectivity_potential', 'pool_particles_with_double_majority')],
              final=row['final']['matched_particles'])), flush=True)
    keys = ('event_hits', 'selected_unique_hits', 'eligible_particles', 'hit_union_potential', 'single_sector_potential',
            'pure_graph_connectivity_potential', 'strict_neural_connectivity_potential', 'structural_connectivity_potential',
            'pool_particles_with_double_majority', 'fit_pool_particles_with_double_majority')
    report = dict(protocol='reconstruction_stage_diagnostics_v1', partition='validation', model_sha256=digest,
                  source_report=str(source.relative_to(ROOT)), sectors_per_event=validation['sectors_per_event'],
                  diagnostic_code_sha256=file_sha256(str(ROOT / 'ml/reconstruction_diagnostics.py')),
                  events=rows, totals={k:sum(r[k] for r in rows) for k in keys},
                  losses={k:sum(r['losses'][k] for r in rows) for k in rows[0]['losses']},
                  final_matched_particles=sum(r['final']['matched_particles'] for r in rows))
    save_json(ROOT / 'reports/reconstruction_diagnostics_validation.json', report)
    print(json.dumps({k:v for k,v in report.items() if k != 'events'}), flush=True)


if __name__ == '__main__':
    main()
