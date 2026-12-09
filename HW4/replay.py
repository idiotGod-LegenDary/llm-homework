"""Replay a simulated route preference change. The program never controls a vehicle."""

import json
import random
from pathlib import Path
from statistics import mean


SEEDS = range(40)
DAYS = 100
CHANGE_DAY = 50
CONFIDENCE = 0.70
ALPHA = 0.25


def route(probability, fallback):
    if probability >= CONFIDENCE:
        return 1
    if probability <= 1 - CONFIDENCE:
        return 0
    return fallback


def replay(seed):
    rng = random.Random(seed)
    actual = [int(rng.random() < (0.15 if day < CHANGE_DAY else 0.85)) for day in range(DAYS)]
    ewma = 0.15
    observations = 10
    b_votes = 1.5
    last_ewma_route = 0
    rows = []
    for day, chosen in enumerate(actual):
        # Predict first. Only the driver's choice for a finished trip enters the update.
        predicted = {
            'frozen': 0,
            'cumulative': route(b_votes / observations, 0),
            'decay': route(ewma, last_ewma_route),
        }
        rows.append({'day': day + 1, 'actual': chosen, 'predicted': predicted})
        last_ewma_route = predicted['decay']
        ewma = (1 - ALPHA) * ewma + ALPHA * chosen
        observations += 1
        b_votes += chosen
    return rows


def measure(rows, policy):
    before = rows[:CHANGE_DAY]
    first = rows[CHANGE_DAY:CHANGE_DAY + 10]
    after = rows[CHANGE_DAY:]

    def accuracy(period):
        return mean(row['predicted'][policy] == row['actual'] for row in period)

    predictions = [row['predicted'][policy] for row in rows]
    delays = next((i + 1 for i, x in enumerate(predictions[CHANGE_DAY:]) if x == 1), None)
    return {
        'before': accuracy(before),
        'first_ten_after_change': accuracy(first),
        'after': accuracy(after),
        'first_B_recommendation_after_change': delays,
        'switches_before_change': sum(a != b for a, b in zip(predictions[:CHANGE_DAY - 1], predictions[1:CHANGE_DAY])),
        'switches_after_change': sum(a != b for a, b in zip(predictions[CHANGE_DAY:-1], predictions[CHANGE_DAY + 1:])),
    }


def main():
    sequences = {str(seed): replay(seed) for seed in SEEDS}
    output = {'seeds': len(sequences), 'days_per_seed': DAYS, 'change_on_day': CHANGE_DAY + 1,
              'alpha': ALPHA, 'confidence': CONFIDENCE, 'policies': {}, 'runs': sequences}
    for policy in ('frozen', 'cumulative', 'decay'):
        stats = [measure(rows, policy) for rows in sequences.values()]
        has_switched = [s['first_B_recommendation_after_change'] for s in stats if s['first_B_recommendation_after_change'] is not None]
        average = {key: round(mean(row[key] for row in stats), 4) for key in (
            'before', 'first_ten_after_change', 'after', 'switches_before_change', 'switches_after_change')}
        average['runs_recommending_B_after_change'] = len(has_switched)
        average['mean_first_B_day_after_change_if_observed'] = round(mean(has_switched), 2) if has_switched else None
        output['policies'][policy] = average
    assert sum(map(len, sequences.values())) == 4000
    assert all(row[0]['predicted'] == {'frozen': 0, 'cumulative': 0, 'decay': 0} for row in sequences.values())
    Path(__file__).with_name('results.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps(output['policies'], indent=2))


if __name__ == '__main__':
    main()
