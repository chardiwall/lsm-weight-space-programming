import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).parent))
import run_dynamics  # noqa: E402
from run_arm import main as run_arm  # noqa: E402
from test_run_arm import tree  # noqa: E402
from lsm_conference.splits import development_records, splits_document  # noqa: E402


def test_dynamics_dry_run(tmp_path, monkeypatch):
    train = tree(tmp_path / 'ibmGestureTrain')
    spec = json.loads((Path(__file__).parents[1] / 'protocol/reservoir.json').read_text())
    spec.update(n=50, grid=[5, 5, 2], n_excitatory=40); (tmp_path / 'spec.json').write_text(json.dumps(spec))
    (tmp_path / 'splits.json').write_text(json.dumps(splits_document(development_records(train))))
    common = ['--seed', '1', '--run-root', str(tmp_path / 'runs'), '--local', str(tmp_path), '--train-root', str(train),
              '--spec', str(tmp_path / 'spec.json'), '--splits', str(tmp_path / 'splits.json')]
    for arm in ('O', 'T'):
        run_arm(['--arm', arm] + common)
    monkeypatch.setattr(run_dynamics, 'N_SAMPLE', 12)
    run_dynamics.main(['--seed', '1', '--run-root', str(tmp_path / 'runs'), '--dev-cache', str(tmp_path / 'dev.npz'),
                       '--spec', str(tmp_path / 'spec.json')])
    d = json.loads((tmp_path / 'runs/1/dynamics.json').read_text())
    assert set(d) == {'O', 'T'} and d['T']['history_rms_v']['w_rec_zero'] >= 0 and -1 <= d['T']['jitter_reliability'] <= 1
