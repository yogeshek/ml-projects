"""
Turn a typed question into a 'view spec' for the demo app.

Claude (on Bedrock) only fills in a fixed template (tool use): which grouping, which filters, how to sort.
It never sees data rows and never writes code; the app runs the spec with pandas on local data.
Names the user types ("Pomona") are matched to real values locally.
If Bedrock is unavailable, a simple keyword parser is used instead.
"""
import difflib
import json
import os
import re

BEDROCK_PROFILE = os.environ.get('DEMO_BEDROCK_PROFILE', 'bedrock')
BEDROCK_REGION = os.environ.get('DEMO_BEDROCK_REGION', 'us-west-2')
BEDROCK_MODEL = os.environ.get('DEMO_BEDROCK_MODEL', 'us.anthropic.claude-opus-5-5')

PERIODS = {'valid': 'Validation (Jul-Aug 2026)', 'test': 'Test (Sep-Nov 2026)'}      # v4_ncci split
SORTS = ['Denied lines', 'Denial rate']
OUTPUTS = ['both', 'chart', 'table']


def _tool(group_labels, filter_labels):
    filter_props = {lab: {'type': 'array', 'items': {'type': 'string'},
                          'description': f'{lab} names as the user wrote them (partial names are fine)'}
                    for lab in filter_labels}
    filter_props['Period'] = {'type': 'array', 'items': {'type': 'string', 'enum': list(PERIODS)},
                              'description': "'valid' = Jul-Aug 2026, 'test' = Sep-Nov 2026; empty = both"}
    return {'toolSpec': {
        'name': 'build_view',
        'description': 'Describe the chart / table the user is asking for.',
        'inputSchema': {'json': {
            'type': 'object',
            'properties': {
                'group_by': {'type': 'string', 'enum': group_labels, 'description': 'What to break the results down by'},
                'filters': {'type': 'object', 'properties': filter_props},
                'sort_by': {'type': 'string', 'enum': SORTS},
                'top_n': {'type': 'integer', 'minimum': 5, 'maximum': 40},
                'output': {'type': 'string', 'enum': OUTPUTS,
                           'description': "What to show: 'table' if the user asks for a table / list / numbers, "
                                          "'chart' if they ask for a chart / graph / plot only, otherwise 'both'"},
                'unsupported': {'type': 'string',
                                'description': 'Any part of the question this view cannot do (e.g. a different metric, '
                                               'comparing two groups side by side, a date range not listed). Empty if none'},
                'explanation': {'type': 'string', 'description': 'One short sentence: how you read the question'},
            },
            'required': ['group_by', 'explanation']}}}}


def ask_claude(question, group_labels, filter_labels):
    import boto3
    client = boto3.Session(profile_name=BEDROCK_PROFILE, region_name=BEDROCK_REGION).client('bedrock-runtime')
    system = ("You help users explore a claims-denial dashboard. The data has one row per charge line with: "
              "facility, rendering provider, payer, place of service, specialty group, provider group, procedure code, "
              "procedure code type, posting month, whether it was denied, and whether the model flagged it. "
              "Metrics shown for each group: lines, denied, denial rate, flagged, precision, recall, denied charges. "
              "The page has three tabs: 'Work queue (unbilled charges)' (charges posted from Dec 2026, not billed yet, scored by "
              "the model; flagged lines, charges at risk, likely reasons), 'Work queue (replay of the test months)' (Sep-Nov 2026 test lines, flagged "
              "lines, charges at risk, likely denial reasons; the work-queue charts and tables are always ordered by "
              "flagged lines) and "
              "'Model performance (history)' (actual denials vs flags; sort_by applies to this tab only). "
              "Always answer by calling build_view. If the question is unclear, pick the most sensible view. "
              "Put anything you cannot express with the fields in 'unsupported' instead of ignoring it.")
    resp = client.converse(
        modelId=BEDROCK_MODEL,
        system=[{'text': system}],
        messages=[{'role': 'user', 'content': [{'text': question}]}],
        toolConfig={'tools': [_tool(group_labels, filter_labels)], 'toolChoice': {'auto': {}}},   # forced choice not supported
        inferenceConfig={"maxTokens": 600})
    texts = []
    for block in resp['output']['message']['content']:
        if 'toolUse' in block:
            return block['toolUse']['input'], resp.get('usage', {})
        if 'text' in block:
            texts.append(block['text'])
    found = re.search(r'\{.*\}', ' '.join(texts), re.S)           # fallback: JSON written as text
    if found:
        return json.loads(found.group(0)), resp.get('usage', {})
    raise ValueError('Claude did not return a view')


KEYWORDS = [  # (words in the question, grouping label); first match wins, so 'provider group' comes before 'provider'
    (('provider group',), 'Provider group'),
    (('provider', 'doctor', 'physician', 'rendering'), 'Rendering provider'),
    (('facility', 'facilities', 'location', 'site'), 'Facility'),
    (('payer', 'insurance', 'plan'), 'Payer (subgrouping)'),
    (('place of service', 'pos'), 'Place of service'),
    (('specialty', 'speciality'), 'Specialty group'),
    (('code type', 'hcpcs'), 'Procedure code type'),
    (('cpt', 'procedure code', 'procedure'), 'Procedure code'),
    (('month', 'monthly', 'trend', 'over time'), 'Posting month'),
]


def keyword_parse(question, group_labels, values_by_filter):
    q = question.lower()
    by_part = q.split(' by ', 1)[1] if ' by ' in q else q
    group = next((lab for words, lab in KEYWORDS if lab in group_labels and any(w in by_part for w in words)),
                 group_labels[0])
    filters = {}
    # 1st: names written after "for ..." / "at ..." (e.g. "for Pomona in the test months"): facility, then payer, provider
    stop = r'(?:in|during|by|with|from|over|top|worst|best|sorted|order|for|at)'
    for phrase in re.finditer(rf'\b(?:for|at|of|in)\s+(?:the\s+)?(.+?)(?=\s+{stop}\b|[,.?]|$)', q):
        name = re.sub(r'\s+(?:office|facility|clinic|site|location|hospital|center|centre)$', '', phrase.group(1).strip())
        if not name or re.fullmatch(r'(?:test|validation|valid)(?:\s+(?:months?|period|data))?', name):
            continue                                     # "in the test months" is a period, not a name
        for lab, values in values_by_filter.items():
            if resolve([name], values):
                filters[lab] = [name]
                break
        if filters:
            break
    # 2nd (only if nothing found): full names that appear anywhere in the question
    if not filters:
        filters = {lab: [v for v in values if len(v) > 3 and v.lower() in q] for lab, values in values_by_filter.items()}
        filters = {k: v for k, v in filters.items() if v}
    # v4 split: validation Jul-Aug 2026, test Sep-Nov 2026 (fixed 2026-12-16; the words were from the first run)
    # line of business (ECM / Non-ECM), when no other line-of-business filter was found
    lob = 'Line of business'
    if lob in values_by_filter and lob not in filters:
        if re.search(r'\bnon[\s-]*ecm\b', q):
            filters[lob] = ['Non-ECM']
        elif re.search(r'\becm\b', q) and not filters:
            filters[lob] = ['ECM']
    period = [p for p, words in [('test', ('test', 'sep', 'oct', 'nov')), ('valid', ('validation', 'valid', 'jul', 'aug'))]
              if any(re.search(rf'\b{w}', q) for w in words)]
    if period:
        filters['Period'] = period
    top = re.search(r'\btop\s+(\d+)', q)
    wants_table = re.search(r'\b(table|list|numbers)\b', q)
    wants_chart = re.search(r'\b(chart|graph|plot|bar)s?\b', q)
    output = 'table' if wants_table and not wants_chart else 'chart' if wants_chart and not wants_table else 'both'
    return {'group_by': group, 'filters': filters, 'sort_by': 'Denial rate' if 'rate' in q else 'Denied lines',
            'top_n': int(top.group(1)) if top else None, 'output': output, 'unsupported': '',
            'explanation': 'Read with the keyword parser (no Bedrock).'}


def resolve(names, options):
    """Match names the user typed to real values: exact, then 'contains', then closest spelling."""
    out = []
    lower = {o.lower(): o for o in options}
    for name in names or []:
        n = name.strip().lower()
        if not n:
            continue
        if n in lower:
            out.append(lower[n])
            continue
        squash = lambda x: re.sub(r'[^a-z0-9]', '', x.lower())       # 'non ecm' = 'Non-ECM'
        same = [o for o in options if squash(o) == squash(n)]
        if same:
            out.extend(same)
            continue
        contains = [o for o in options if n in o.lower()]
        if contains:
            out.extend(contains[:10])
            continue
        close = difflib.get_close_matches(name, options, n=3, cutoff=0.6)
        if close:
            out.extend(close)
            continue
        # typo inside one word of a longer name, e.g. "pomana" -> "Davita Pomona"
        words = [w for w in re.split(r'[\s\-/,]+', n) if len(w) >= 4]
        hits = [o for o in options
                if any(difflib.get_close_matches(w, re.split(r'[\s\-/,]+', o.lower()), n=1, cutoff=0.8) for w in words)]
        out.extend(hits[:10])
    return list(dict.fromkeys(out))


def interpret(question, group_labels, values_by_filter, use_claude=True):
    """Return (spec with resolved filter values, source, note)."""
    source, note = 'keywords', ''
    spec = None
    if use_claude:
        try:
            spec, usage = ask_claude(question, group_labels, list(values_by_filter))
            source = 'Claude (Bedrock)'
            note = f"{usage.get('inputTokens', '?')} + {usage.get('outputTokens', '?')} tokens"
        except Exception as e:                      # network, expired SSO login, permissions, ...
            note = f'Bedrock unavailable ({type(e).__name__}); used the keyword parser'
    if spec is None:
        spec = keyword_parse(question, group_labels, values_by_filter)
    resolved = {lab: resolve(spec.get('filters', {}).get(lab, []), values_by_filter[lab]) for lab in values_by_filter}
    spec['resolved_filters'] = {k: v for k, v in resolved.items() if v}
    spec['period'] = [p for p in spec.get('filters', {}).get('Period', []) if p in PERIODS]
    if spec.get('output') not in OUTPUTS:
        spec['output'] = 'both'
    spec['unsupported'] = (spec.get('unsupported') or '').strip()
    if spec.get('group_by') not in group_labels:
        spec['group_by'] = group_labels[0]
    return spec, source, note


if __name__ == '__main__':                          # quick manual test: python query_assistant.py "question"
    import sys
    q = ' '.join(sys.argv[1:]) or 'denials by provider for Pomona in the test months'
    print(json.dumps(interpret(q, ['Facility', 'Rendering provider', 'Posting month'],
                               {'Facility': ['POMONA VALLEY HOSPITAL'], 'Payer (subgrouping)': ['MEDICARE'],
                                'Rendering provider': ['DOE JOHN MD']}), indent=2, default=str))
