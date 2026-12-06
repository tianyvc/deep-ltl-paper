"""Validate the machine-readable Stage 1 reproduction protocol."""
import argparse
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configurations/reproduction_protocol.json"
TASKS = ROOT / "configurations/paper_tasks.json"
MODEL = ROOT / "src/model/tlt_sequence.py"
PPO = ROOT / "src/torch_ac/algos/tlt_ppo.py"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    paper_tasks = json.loads(TASKS.read_text(encoding="utf-8"))["environments"]
    assert spec["protocol_version"] == "hiltl-paper-reproduction-v1"
    assert set(spec["environments"]) == {"PointLtl2-v0", "LetterEnv-v0", "FlatWorld-v0"}
    assert spec["training"] == {
        "timesteps": 1000000,
        "seeds": [1, 2, 3, 4, 5],
        "minibatch_size": 64,
        "learning_rate": 0.0003,
        "actor_advantage_clip": [-1.0, 1.0],
        "mc_loss_weight": 0.3,
        "evaluation_episodes_per_seed": 500,
    }
    expected = set(paper_tasks)
    assert set(spec["tasks"]["finite"]) == expected
    assert set(spec["tasks"]["recurrent_diagnostic"]) == expected
    for env in expected:
        current = {item["id"]: item["formula"] for item in paper_tasks[env]["finite"]}
        declared = {item["id"]: item["formula"] for item in spec["tasks"]["finite"][env]}
        assert current == declared, (env, current, declared)
    from model.tlt_sequence import CONFIGURATIONS

    assert set(CONFIGURATIONS) == set(spec["configurations"])
    source = MODEL.read_text(encoding="utf-8")
    ppo_source = PPO.read_text(encoding="utf-8")
    checks = {
        "fixed_gate": "torch.sigmoid(3*(proximity[:,0]-.5))" in source,
        "mc_weight": "lambda_long=.3" in ppo_source,
        "three_gat_layers": "for conv,mlp,norm,pool in zip(self.convs,self.transforms,self.norms,self.pools)" in source,
        "options_explicitly_historical": not "full_all" in source,
    }
    assert all(checks.values()), checks
    result = {
        "protocol_version": spec["protocol_version"],
        "paper_source_sha256": digest(ROOT / spec["paper_source"]),
        "task_source_sha256": digest(TASKS),
        "implementation_sources": {str(p.relative_to(ROOT)): digest(p) for p in [MODEL, PPO]},
        "declared_training": spec["training"],
        "declared_configurations": spec["configurations"],
        "historical_reference": spec["historical_reference"],
        "known_implementation_gaps": spec["known_implementation_gaps"],
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
