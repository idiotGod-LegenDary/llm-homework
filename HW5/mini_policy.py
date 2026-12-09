"""A reproducible policy-update experiment on synthetic modulo-three tasks."""

import json
from pathlib import Path

import numpy as np


SEEDS = (17, 29, 43, 71, 103)
STEPS, BATCH, GROUP = 80, 36, 4
METHODS = ('sft', 'group_exact', 'group_misspecified')


def probabilities(logits):
    numerators = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return numerators / numerators.sum(axis=-1, keepdims=True)


def instances(rng, start, end, count):
    left, right = rng.integers(start, end, size=(2, count))
    context = (left % 3) * 3 + (right % 3)
    correct = (2 * left + right) % 3
    affected = (left % 3 == 2) & (right % 3 == 1)
    return context, correct, affected


def train(seed, method, evaluation):
    examples = np.random.default_rng(seed)
    sample = np.random.default_rng(seed + 10000)
    policy = np.zeros((9, 3), dtype=np.float64)
    actions = np.eye(3)
    logs = []
    for step in range(STEPS):
        contexts, gold, affected = instances(examples, 0, 40, BATCH)
        probs = probabilities(policy[contexts])
        if method == 'sft':
            gradient = actions[gold] - probs
            statistics = {'loss': float(-np.log(probs[np.arange(BATCH), gold]).mean())}
        else:
            samples = np.array([sample.choice(3, size=GROUP, p=p) for p in probs])
            reward_target = np.where(affected, (gold + 1) % 3, gold) if method == 'group_misspecified' else gold
            reward = (samples == reward_target[:, None]).astype(float)
            scale = reward.std(axis=1, keepdims=True)
            advantages = (reward - reward.mean(axis=1, keepdims=True)) / (scale + 1e-8)
            if step == 0:
                assert np.allclose(advantages.sum(axis=1), 0)
                assert np.all(advantages[scale[:, 0] == 0] == 0)
            gradient = (advantages[..., None] * (actions[samples] - probs[:, None, :])).mean(axis=1)
            statistics = {'proxy_reward': float(reward.mean()), 'zero_advantage_groups': int(np.count_nonzero(scale == 0))}
        aggregate = np.zeros_like(policy)
        np.add.at(aggregate, contexts, gradient)
        policy += 0.85 * aggregate / BATCH
        logs.append({'step': step + 1, **statistics})

    contexts, gold, affected = evaluation
    final = probabilities(policy[contexts])
    predict = final.argmax(axis=1)
    loss = -np.log(final[np.arange(len(gold)), gold])
    return {'accuracy': float((predict == gold).mean()), 'affected_accuracy': float((predict[affected] == gold[affected]).mean()),
            'unaffected_accuracy': float((predict[~affected] == gold[~affected]).mean()),
            'gold_probability': float(final[np.arange(len(gold)), gold].mean()), 'heldout_log_loss': float(loss.mean()),
            'trajectory': logs}


def main():
    evaluation = instances(np.random.default_rng(20261209), 40, 80, 450)
    seed_results = {method: {str(seed): train(seed, method, evaluation) for seed in SEEDS} for method in METHODS}
    keys = ('accuracy', 'affected_accuracy', 'unaffected_accuracy', 'gold_probability', 'heldout_log_loss')
    summary = {method: {key: round(float(np.mean([run[key] for run in runs.values()])), 6) for key in keys}
               for method, runs in seed_results.items()}
    data = {'numpy': np.__version__, 'seeds': list(SEEDS), 'steps': STEPS, 'prompts_per_step': BATCH,
            'answers_per_group': GROUP, 'eval_n': len(evaluation[1]), 'affected_eval_n': int(evaluation[2].sum()),
            'summary': summary, 'runs': seed_results}
    Path(__file__).with_name('results.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in data.items() if k != 'runs'}, indent=2))


if __name__ == '__main__':
    main()
