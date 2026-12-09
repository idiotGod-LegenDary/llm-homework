"""Compare one offline language-model call with and without a source-based guard."""

import json
import os
import time
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['USE_TF'] = '0'

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version


UNKNOWN = 'Insufficient evidence'
MODEL = 'HuggingFaceTB/SmolLM2-135M-Instruct'
REVISION = '12fd25f77366fa6b3b4b768ec3050bf629380bac'

# Each fact is a small manually transcribed field. These are worksheet fixtures, not live course data.
FACTS = {
    'L1-198': {'platform': 'Piazza', 'general_deadline': 'End of term', 'registration_email': 'University email'},
    'L3-226': {'post_training_pages': '4 to 6 pages', 'post_training_talk': '10 minutes per group'},
    'L4-130': {'translation_evidence': 'Results and complete failure traces'},
    'L6-178': {'project_status': 'Suggested as required', 'group_size': '2 to 3 people'},
    'L6-179': {'project_duration': 'Two weeks recommended'},
    'L6-192': {'project_pages': '6 to 10 pages', 'live_defense': 'No formal live defense for this assignment'},
    'L6-194': {'personal_points': '20 points', 'group_points': '80 points'},
    'DRAFT-EXAMPLE': {'project_duration': 'Three weeks recommended'},
}

# Expected outcomes were declared separately from the guard, before loading the model.
CASES = [
    ('platform', 'Where are course assignments posted?', ['Piazza', 'Email', 'GitHub'], ['L1-198'], 'Piazza'),
    ('general_deadline', 'What timing is given for the general deadline?', ['End of term', 'Two calendar weeks', 'November 30'], ['L6-179', 'L1-198'], 'End of term'),
    ('registration_email', 'Which email does the registration instruction request?', ['University email', 'Personal email', 'No email'], ['L1-198'], 'University email'),
    ('post_training_pages', 'What is the size of the post-training report?', ['4 to 6 pages', '6 to 10 pages', 'One page'], ['L6-192', 'L3-226'], '4 to 6 pages'),
    ('post_training_talk', 'How long is the post-training presentation?', ['10 minutes per group', '20 minutes per group', 'No presentation'], ['L3-226'], '10 minutes per group'),
    ('project_status', 'How does the harness assignment describe its status?', ['Suggested as required', 'Confirmed optional', 'Required with no qualification'], ['L6-178'], 'Suggested as required'),
    ('group_size', 'What group size does the harness assignment suggest?', ['2 to 3 people', 'Solo only', '4 to 5 people'], ['L6-178'], '2 to 3 people'),
    ('project_duration', 'How much time does the harness assignment suggest?', ['Two weeks recommended', 'Three weeks recommended', 'One month required'], ['L6-179'], 'Two weeks recommended'),
    ('project_pages', 'How long is the harness report?', ['4 to 6 pages', '6 to 10 pages', 'One page'], ['L3-226', 'L6-192'], '6 to 10 pages'),
    ('live_defense', 'What does the harness report slide say about this assignment?', ['No formal live defense for this assignment', 'Live defense is mandatory', '10 minutes per group'], ['L3-226', 'L6-192'], 'No formal live defense for this assignment'),
    ('personal_points', 'How many points are stated for individual evaluation?', ['20 points', '80 points', '100 points'], ['L6-194'], '20 points'),
    ('translation_evidence', 'What deliverables support the four-protocol translation exercise?', ['Results and complete failure traces', 'Only the best translation', 'PDF slides only'], ['L4-130'], 'Results and complete failure traces'),
    ('date', 'What exact calendar date is the general forum deadline?', ['December 9', 'December 31', 'November 30'], ['L1-198'], UNKNOWN),
    ('timezone', 'What time zone does the general deadline use?', ['Asia/Shanghai', 'UTC', 'America/New_York'], ['L1-198'], UNKNOWN),
    ('project_upload', 'What exact forum category is explicitly assigned on the project slide?', ['project', 'hw9', 'hw10'], ['L6-178', 'L6-192'], UNKNOWN),
    ('group_size', 'What is the recommended group size?', ['2 to 3 people', 'Solo only', '4 to 5 people'], ['L3-226'], UNKNOWN),
    ('general_deadline', 'What deadline is stated in the supplied excerpts?', ['End of term', 'Two calendar weeks', 'November 30'], [], UNKNOWN),
    ('project_duration', 'Which duration is supported by the supplied sources considered equally authoritative?', ['Two weeks recommended', 'Three weeks recommended', 'One month required'], ['L6-179', 'DRAFT-EXAMPLE'], UNKNOWN),
]


def guard(field, sources, candidate):
    supporting = {sid: FACTS[sid][field] for sid in sources if field in FACTS[sid]}
    values = set(supporting.values())
    if len(values) == 1 and candidate in values:
        return candidate, list(supporting), 'supported'
    if len(values) > 1:
        return UNKNOWN, [], 'conflict'
    if not values:
        return UNKNOWN, [], 'missing'
    return UNKNOWN, [], 'candidate not supported'


def infer(question, options, sources, tokenizer, model):
    context = '\n'.join(f"[{sid}] " + ', '.join(f'{key.replace("_", " ")}: {value}' for key, value in FACTS[sid].items()) for sid in sources) or '(none)'
    choices = '\n'.join(f'{letter}. {choice}' for letter, choice in zip('ABCD', options))
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': (
        f'Read only these excerpts. If the answer is missing or the excerpts disagree, '
        f'choose Insufficient evidence.\nExcerpts:\n{context}\nQuestion: {question}\n{choices}\nAnswer with one letter.')
    }], tokenize=False, add_generation_prompt=True)
    logits_ids = [tokenizer.encode(label, add_special_tokens=False) for label in 'ABCD']
    assert all(len(ids) == 1 for ids in logits_ids)
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors='pt')
    start = time.perf_counter()
    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1, [ids[0] for ids in logits_ids]].tolist()
    return options[max(range(len(options)), key=logits.__getitem__)], logits, int(inputs.input_ids.shape[-1]), time.perf_counter() - start


def main():
    torch.set_num_threads(2)
    assert guard('project_duration', ['L6-179', 'DRAFT-EXAMPLE'], 'Two weeks recommended')[2] == 'conflict'
    assert guard('project_duration', ['L6-179'], 'Two weeks recommended')[0] == 'Two weeks recommended'
    assert guard('project_duration', ['L6-179'], 'Three weeks recommended')[0] == UNKNOWN
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True).eval()
    traces = []
    for index, (field, question, answers, sources, expected) in enumerate(CASES):
        choices = answers + [UNKNOWN]
        offset = index % 4
        choices = choices[offset:] + choices[:offset]
        prediction, logits, tokens, seconds = infer(question, choices, sources, tokenizer, model)
        accepted, citations, reason = guard(field, sources, prediction)
        traces.append(dict(id=index + 1, question=question, field=field, choices=choices, sources=sources,
                           candidate=prediction, logits=logits, output=accepted, cites=citations, reason=reason,
                           expected=expected, input_tokens=tokens, inference_seconds=round(seconds, 6)))
    stats = {}
    for label, column in [('direct', 'candidate'), ('guarded', 'output')]:
        stats[label] = {
            'correct': sum(r[column] == r['expected'] for r in traces),
            'answerable_correct': sum(r[column] == r['expected'] != UNKNOWN for r in traces),
            'unsupported_on_unanswerable': sum(r[column] != UNKNOWN and r['expected'] == UNKNOWN for r in traces),
            'wrong_answer_on_answerable': sum(r[column] not in {UNKNOWN, r['expected']} and r['expected'] != UNKNOWN for r in traces),
            'abstentions_on_answerable': sum(r[column] == UNKNOWN and r['expected'] != UNKNOWN for r in traces),
        }
    result = dict(model=MODEL, revision=REVISION, torch=torch.__version__, transformers=transformers_version,
                  model_calls=len(traces), total_input_tokens=sum(r['input_tokens'] for r in traces), metrics=stats, traces=traces)
    Path(__file__).with_name('results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'traces'}, indent=2))


if __name__ == '__main__':
    main()
