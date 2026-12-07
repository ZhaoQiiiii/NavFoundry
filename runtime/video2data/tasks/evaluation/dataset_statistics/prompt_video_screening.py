"""Aggregate execution and judgments without turning model agreement into truth."""


def summarize(results, expected):
    succeeded = [r for r in results if r.get('execution') == 'succeeded']
    findings = [f for r in succeeded for f in r['judgment']['findings']]
    checks = [c for r in succeeded for c in r['judgment']['checks']]
    problems = [f for f in findings if f['severity'] == 'problem']
    uncertainties = [f for f in findings if f['severity'] == 'uncertain']
    if problems or any(c['status'] == 'fail' for c in checks):
        status = 'reject'
    elif uncertainties or any(c['status'] == 'uncertain' for c in checks):
        status = 'review'
    else:
        status = 'retain_candidate'
    if len(succeeded) != expected:
        # A visible candidate is retained even if another call fails, but this
        # sample must not be described as fully checked or eligible for release.
        execution = 'incomplete'
        if status == 'retain_candidate':
            status = 'incomplete'
    else:
        execution = 'succeeded'
    return {'execution': execution, 'status': status, 'findings': findings,
            'expected_calls': expected, 'successful_calls': len(succeeded),
            'failed_calls': len(results)-len(succeeded),
            'human_review': 'unreviewed', 'training_eligible': False}
