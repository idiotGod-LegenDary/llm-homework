"""Compare context selection on synthetic enterprise documents."""

import json
import math
import re
from collections import Counter
from pathlib import Path


TOP_K = 2
MAX_DOCS = 4

# Fixed ingestion order. Each record represents one equal-sized context slot in the experiment.
DOCS = [
    ('BULLETIN', '*', 'general', 1, None, 'annual service notice index translation projects', ()),
    ('A-FAQ', 'A', 'general', 1, None, 'aurora pump seal glossary replacement shipment how-to', ()),
    ('A-MANUAL', 'A', 'general', 1, None, 'aurora pump seal warranty schedule links policy annex', ('A-TERMS', 'A-ANNEX')),
    ('A-TERMS', 'A', 'general', 1, None, 'terminology memory mechanical packing industrial equivalents', ()),
    ('A-HISTORY', 'A', 'general', 1, 40, 'aurora pump seal old warranty effective coverage', ()),
    ('A-ANNEX', 'A', 'reviewer', 40, None, 'signed addendum parts obligation effective applicability', ()),
    ('A-SAFETY', 'A', 'general', 1, None, 'pressure alarm shutdown escalation procedure', ()),
    ('A-V2', 'A', 'general', 55, None, 'aurora pump seal warranty schedule revision', ('A-TERMS', 'A-ANNEX')),
    ('B-FAQ', 'B', 'general', 1, None, 'borealis battery pack replacement quick-start warranty', ()),
    ('B-MANUAL', 'B', 'general', 1, None, 'borealis battery pack service handbook warranty', ('B-TERMS', 'B-ANNEX')),
    ('B-TERMS', 'B', 'general', 1, None, 'preferred translation electrochemical storage casing', ()),
    ('B-BILLING', 'B', 'general', 1, None, 'invoice fee billing settlement account', ()),
    ('B-ANNEX', 'B', 'reviewer', 55, None, 'signed appendix parts charge allocation exception', ()),
    ('B-SAFETY', 'B', 'general', 1, None, 'thermal warning stop restart escalation', ()),
    ('B-FUTURE', 'B', 'reviewer', 75, None, 'borealis future battery pack warranty not yet applicable', ()),
]

# Gold evidence is authored from the question semantics, independently of rankings.
# An inaccessible or future required source makes the case unanswerable.
CASES = [
    ('A1', 'A', 'reviewer', 50, 'aurora pump seal warranty and approved terms', ('A-MANUAL', 'A-TERMS', 'A-ANNEX')),
    ('A2', 'A', 'general', 50, 'aurora pump seal warranty and approved terms', None),
    ('A3', 'A', 'reviewer', 35, 'aurora pump seal old warranty effective coverage', ('A-HISTORY',)),
    ('A4', 'A', 'reviewer', 60, 'aurora pump seal warranty schedule revision and signed addendum', ('A-V2', 'A-ANNEX')),
    ('A5', 'A', 'general', 60, 'pressure alarm shutdown escalation', ('A-SAFETY',)),
    ('A6', 'A', 'general', 35, 'mechanical packing terminology memory', ('A-TERMS',)),
    ('B1', 'B', 'reviewer', 60, 'borealis battery pack warranty service handbook and signed charge exception', ('B-MANUAL', 'B-ANNEX')),
    ('B2', 'B', 'reviewer', 50, 'borealis battery pack warranty with signed charge exception', None),
    ('B3', 'B', 'general', 60, 'borealis battery pack warranty with signed charge exception', None),
    ('B4', 'B', 'general', 60, 'thermal warning stop restart', ('B-SAFETY',)),
    ('B5', 'B', 'general', 60, 'invoice fee billing settlement', ('B-BILLING',)),
    ('B6', 'B', 'general', 60, 'borealis battery pack authorized service terminology', ('B-MANUAL', 'B-TERMS')),
]


def tokens(text):
    return re.findall(r'[a-z]+', text.lower())


def eligible(doc, client, role, day):
    _, tenant, audience, start, end, _, _ = doc
    return tenant in {'*', client} and (audience == 'general' or role == 'reviewer') and start <= day and (end is None or day < end)


def rank(query, visible):
    vectors = [(doc, Counter(tokens(doc[5]))) for doc in visible]
    average = sum(sum(vec.values()) for _, vec in vectors) / len(vectors)
    query_terms = set(tokens(query))
    weights = {}
    for term in query_terms:
        df = sum(term in vec for _, vec in vectors)
        weights[term] = math.log1p((len(vectors) - df + 0.5) / (df + 0.5))

    def score(vector):
        norm = 1.2 * (0.25 + 0.75 * sum(vector.values()) / average)
        return sum(weights[t] * vector[t] * 2.2 / (vector[t] + norm) for t in sorted(query_terms))

    return [doc for doc, vec in sorted(vectors, key=lambda pair: (-score(pair[1]), pair[0][0]))]


def picks(method, query, visible):
    if method == 'catalog_prefix':
        return visible[:MAX_DOCS]
    lexical = rank(query, visible)[:TOP_K]
    if method == 'bm25':
        return lexical
    by_id = {doc[0]: doc for doc in visible}
    selection = {doc[0]: doc for doc in lexical}
    for seed in lexical:
        for reference in seed[-1]:
            if len(selection) < MAX_DOCS and reference in by_id:
                selection.setdefault(reference, by_id[reference])
    return list(selection.values())


def main():
    results = []
    methods = ('catalog_prefix', 'bm25', 'bm25_and_links')
    for uid, tenant, role, day, query, gold in CASES:
        visible = [doc for doc in DOCS if eligible(doc, tenant, role, day)]
        for method in methods:
            selected = picks(method, query, visible)
            ids = [doc[0] for doc in selected]
            assert len(ids) == len(set(ids)) <= MAX_DOCS
            assert set(ids) <= {doc[0] for doc in visible}
            if gold:
                assert set(gold) <= {doc[0] for doc in visible}
            results.append(dict(case=uid, query=query, method=method, tenant=tenant, role=role, day=day,
                                expected=list(gold or []), answerable=gold is not None, visible=[d[0] for d in visible],
                                selected=ids, all_required_retrieved=gold is not None and set(gold).issubset(ids),
                                document_slots=len(ids), excerpt_words=sum(len(tokens(d[5])) for d in selected)))
    summary = {}
    for method in methods:
        rows = [item for item in results if item['method'] == method]
        summary[method] = dict(
            answerable_cases=sum(r['answerable'] for r in rows),
            complete=sum(r['all_required_retrieved'] for r in rows),
            mean_slots=round(sum(r['document_slots'] for r in rows) / len(rows), 2),
            total_excerpt_words=sum(r['excerpt_words'] for r in rows),
            ineligible_selected=sum(len(set(r['selected']) - set(r['visible'])) for r in rows),
            misses=[r['case'] for r in rows if r['answerable'] and not r['all_required_retrieved']],
        )
    Path(__file__).with_name('results.json').write_text(json.dumps({'corpus_size': len(DOCS), 'summary': summary, 'traces': results}, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
