"""Validate the machine-readable Stage 1 reproduction protocol."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configurations/reproduction_protocol.json"
TASKS = ROOT / "configurations/paper_tasks.json"
MODEL = ROOT / "src/model/tlt_sequence.py"
PPO = ROOT / "src/torch_ac/algos/tlt_ppo.py"
PPO_CONFIG = ROOT / "src/config/ppo_config.py"
PPO_BASE = ROOT / "src/torch_ac/algos/ppo.py"
TRAIN = ROOT / "src/train/train_tlt.py"
MAPPING = ROOT / "results/validation/stage0-20261206/mapping.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    paper_tasks = json.loads(TASKS.read_text(encoding="utf-8"))["environments"]
    assert spec["protocol_version"] == "hiltl-paper-reproduction-v1"
    assert set(spec["environments"]) == set(paper_tasks)
    assert spec["training"] == {
        "timesteps": 1000000,
        "seeds": [1, 2, 3, 4, 5],
        "minibatch_size": 64,
        "learning_rate": 0.0003,
        "actor_advantage_clip": [-1.0, 1.0],
        "mc_loss_weight": 0.3,
    }
    assert spec["evaluation"]["episodes_per_seed"] == 500
    assert spec["evaluation"]["episode_allocation_across_tasks"] is None
    for declared_group, source_group in [("finite", "finite"), ("recurrent_diagnostic", "recurrent")]:
        assert spec["tasks"][declared_group] == {
            env: groups[source_group] for env, groups in paper_tasks.items()
        }, declared_group
    from model.tlt_sequence import CONFIGURATIONS
    assert set(CONFIGURATIONS) == set(spec["configurations"])
    for config, (hv, msgnn, tracking) in CONFIGURATIONS.items():
        assert spec["configurations"][config] == dict(hv=hv, msgnn=msgnn, tracking=tracking, options=False), config
    assert spec["historical_reference"]["supported_by_maintained_entrypoint"] is False
    assert "full_all" not in CONFIGURATIONS
    mapping = json.loads(MAPPING.read_text(encoding="utf-8"))
    for env in paper_tasks:
        observed = {row["task"]: row["actual_states"] for row in mapping["tasks"]
                    if row["env"] == env and row["group"] == "finite"}
        assert observed == spec["automata"]["maintained_state_counts"], (env, observed)
    result = {
        "protocol_version": spec["protocol_version"],
        "protocol_sha256": digest(PROTOCOL),
        "paper_source_sha256": digest(ROOT / spec["paper_source"]),
        "task_source_sha256": digest(TASKS),
        "implementation_sources": {str(p.relative_to(ROOT)): digest(p) for p in [MODEL, PPO, PPO_CONFIG, PPO_BASE, TRAIN]},
        "declared_training": spec["training"],
        "declared_evaluation": spec["evaluation"],
        "declared_configurations": spec["configurations"],
        "historical_reference": spec["historical_reference"],
        "implementation_coverage": spec["implementation_coverage"],
        "checks": {
            "finite_and_recurrent_tasks_match": True,
            "maintained_configuration_flags_match": True,
            "options_recorded_as_historical": True,
            "automaton_counts_match_stage0_evidence": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
