#!/usr/bin/env python3
"""Serial, deterministic multi-session token replay against vLLM completions."""
import argparse
import collections
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def snapshot_metrics(url, path):
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            path.write_bytes(response.read())
        return None
    except Exception as exc:
        return f'{type(exc).__name__}: {exc}'


def metrics_delta(before, after):
    pattern = re.compile(r'^([^#].*?)\s+([-+0-9.eE]+)(?:\s+\d+)?$')
    def parse(path):
        samples = {}
        for line in path.read_text().splitlines():
            match = pattern.match(line)
            if match:
                value = float(match.group(2))
                if math.isfinite(value):
                    samples[match.group(1)] = value
        return samples
    x, y = parse(before), parse(after)
    return {k: {'before': x[k], 'after': y[k], 'delta': y[k] - x[k]}
            for k in sorted(x.keys() & y.keys())}


def run_one(row, endpoint, model, timeout, gap_scale, salt_mode, seed):
    if gap_scale:
        time.sleep(max(0.0, row['pre_gap']) * gap_scale)
    request_id = row['request_id']
    body = {'model': model, 'prompt': row['input_ids'], 'max_tokens': row['max_tokens'],
            'temperature': 0, 'seed': seed, 'ignore_eos': True, 'stream': True,
            'stream_options': {'include_usage': True}, 'return_token_ids': True,
            'request_id': request_id}
    if salt_mode == 'session':
        body['cache_salt'] = row['cache_salt']
    request = urllib.request.Request(endpoint, data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', 'X-Request-Id': request_id}, method='POST')
    start_ns = time.monotonic_ns()
    result = {k: row[k] for k in ('request_id', 'session_id', 'session_rank', 'request_index',
        'source', 'phase', 'trace_row', 'prompt_sha256', 'input_tokens', 'historical_prefix_tokens',
        'max_tokens', 'pre_gap')}
    result.update(send_utc=iso(), send_monotonic_ns=start_ns, events=[], output_token_ids=[], output_text='', usage=None,
        actual_cached_tokens=None, non_cached_prompt_tokens=None, historical_unreused_tokens=None,
        actual_forward_prompt_tokens=None, actual_forward_source=None,
        experimental_l2_cached_tokens=None, experimental_l2_source=None,
        first_token_ttft_s=None, first_text_ttft_s=None, e2e_s=None, finish_reason=None,
        done_marker=False, status='error', error=None)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            result['http_status'] = resp.status
            for raw_line in resp:
                line = raw_line.decode('utf-8').strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                elapsed = (time.monotonic_ns() - start_ns) / 1e9
                if data == '[DONE]':
                    result['done_marker'] = True
                    break
                event = json.loads(data)
                result['events'].append({'elapsed_s': elapsed, 'data': event})
                if event.get('error'):
                    raise RuntimeError(f"server SSE error: {event['error']}")
                if event.get('usage') is not None:
                    result['usage'] = event['usage']
                for choice in event.get('choices', []):
                    if choice.get('index', 0) != 0:
                        raise RuntimeError('unexpected completion index')
                    tokens = choice.get('token_ids') or []
                    txt = choice.get('text') or ''
                    if tokens and result['first_token_ttft_s'] is None:
                        result['first_token_ttft_s'] = elapsed
                    if txt and result['first_text_ttft_s'] is None:
                        result['first_text_ttft_s'] = elapsed
                    result['output_token_ids'].extend(tokens)
                    result['output_text'] += txt
                    if choice.get('finish_reason') is not None:
                        result['finish_reason'] = choice['finish_reason']
        usage = result['usage'] or {}
        cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
        if cached is not None:
            if not isinstance(cached, int) or not 0 <= cached <= row['input_tokens']:
                raise ValueError(f'invalid server cached_tokens: {cached!r}')
            result['actual_cached_tokens'] = cached
            result['non_cached_prompt_tokens'] = row['input_tokens'] - cached
            result['historical_unreused_tokens'] = max(0, row['historical_prefix_tokens'] - cached)
        issues = []
        observability = []
        if not result['done_marker']:
            issues.append('missing [DONE]')
        if result['first_token_ttft_s'] is None:
            observability.append('missing token-ID streaming TTFT')
        if usage.get('prompt_tokens') != row['input_tokens']:
            issues.append('missing or mismatched server prompt_tokens')
        if result['output_token_ids'] and usage.get('completion_tokens') != len(result['output_token_ids']):
            issues.append('missing or mismatched completion token count')
        if result['output_token_ids'] and len(result['output_token_ids']) != row['max_tokens']:
            issues.append('unexpected output length')
        if result['actual_cached_tokens'] is None:
            observability.append('missing server cached_tokens')
        if result['finish_reason'] is None:
            issues.append('missing finish reason')
        if issues:
            raise ValueError('; '.join(issues))
        result['observability_errors'] = observability
        result['status'] = 'incomplete' if observability else 'ok'
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        if isinstance(exc, urllib.error.HTTPError):
            result['http_status'] = exc.code
            result['http_error_body'] = exc.read().decode('utf-8', errors='replace')
    result['end_monotonic_ns'] = time.monotonic_ns()
    result['e2e_s'] = (result['end_monotonic_ns'] - start_ns) / 1e9
    result['end_utc'] = iso()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--trace', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--url', default='http://127.0.0.1:8000/v1/completions')
    p.add_argument('--model', required=True)
    p.add_argument('--mode', required=True, choices=('raw', 'compressed'))
    p.add_argument('--physical-kv-bytes', type=int, required=True,
        help='declared common GPU cache pool budget; must be independently checked from runtime evidence')
    p.add_argument('--runtime-evidence', type=Path, help='JSON copy of measured budget/backend configuration')
    p.add_argument('--gap-scale', type=float, default=0.0,
        help='multiply recorded pre_gap before each request; 0 gives controlled serial round robin')
    p.add_argument('--salt', choices=('session', 'none'), default='session')
    p.add_argument('--seed', type=int, default=20261116)
    p.add_argument('--timeout', type=float, default=1200)
    p.add_argument('--sessions', type=int, help='use first N session ranks from prepared trace')
    p.add_argument('--turns', type=int, help='use first N turns in each selected session')
    p.add_argument('--max-requests', type=int, help='stop after first N requests of round-robin order')
    p.add_argument('--metrics-url', help='defaults to the /metrics path of the server URL')
    a = p.parse_args()
    if a.out.exists():
        p.error(f'output already exists: {a.out}')
    if a.physical_kv_bytes <= 0 or a.gap_scale < 0 or any(
            x is not None and x <= 0 for x in (a.sessions, a.turns, a.max_requests)):
        p.error('invalid budget or gap scale')
    rows = [json.loads(line) for line in a.trace.open(encoding='utf-8')]
    if not rows:
        p.error('empty trace')
    groups = collections.defaultdict(list)
    for row in rows:
        if len(row['input_ids']) != row['input_tokens']:
            raise ValueError(f'token length mismatch: {row["request_id"]}')
        digest = hashlib.sha256(json.dumps(row['input_ids'], separators=(',', ':')).encode()).hexdigest()
        if digest != row['prompt_sha256']:
            raise ValueError(f'token hash mismatch: {row["request_id"]}')
        groups[row['session_rank']].append(row)
    for rank, group in groups.items():
        group.sort(key=lambda x: x['request_index'])
        if [x['request_index'] for x in group] != list(range(len(group))):
            raise ValueError(f'session {rank} has non-contiguous turns')
    if a.sessions is not None:
        groups = {k: groups[k] for k in sorted(groups)[:a.sessions]}
    if a.turns is not None:
        groups = {k: v[:a.turns] for k, v in groups.items()}
    order = [r for turn in range(max(len(g) for g in groups.values()))
             for rank, group in sorted(groups.items()) for r in group if r['request_index'] == turn]
    if a.max_requests is not None:
        order = order[:a.max_requests]
    a.out.mkdir(parents=True)
    manifest_path = a.trace.parent / 'manifest.json'
    config = {'trace_sha256': file_sha(a.trace), 'trace_manifest_sha256': file_sha(manifest_path) if manifest_path.exists() else None,
        'request_ids': [x['request_id'] for x in order], 'endpoint': a.url, 'model': a.model,
        'mode': a.mode, 'physical_kv_bytes_declared': a.physical_kv_bytes,
        'physical_budget_independently_verified': False, 'runtime_evidence': json.loads(a.runtime_evidence.read_text()) if a.runtime_evidence else None,
        'schedule': 'serial round-robin turns; each request completes before the next',
        'gap_scale': a.gap_scale, 'salt': a.salt, 'seed': a.seed,
        'sessions_limit': a.sessions, 'turns_limit': a.turns, 'max_requests': a.max_requests,
        'sampling': {'temperature': 0, 'ignore_eos': True, 'return_token_ids': True},
        'started_utc': iso(), 'requested_count': len(order)}
    (a.out / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
    u = urllib.parse.urlsplit(a.url)
    metrics_url = a.metrics_url or urllib.parse.urlunsplit((u.scheme, u.netloc, '/metrics', '', ''))
    metrics_errors = {'url': metrics_url, 'before': snapshot_metrics(metrics_url, a.out / 'metrics_before.prom')}
    started_ns = time.monotonic_ns()
    failures = 0
    incomplete = 0
    with (a.out / 'requests.jsonl').open('x', encoding='utf-8') as f:
        for index, row in enumerate(order):
            result = run_one(row, a.url, a.model, a.timeout, a.gap_scale, a.salt, a.seed)
            result['replay_order'] = index
            f.write(json.dumps(result, ensure_ascii=False, separators=(',', ':')) + '\n')
            f.flush()
            print(json.dumps({k: result[k] for k in ('replay_order', 'request_id', 'status',
                'first_token_ttft_s', 'actual_cached_tokens', 'error')}
                | {'observability_errors': result.get('observability_errors', [])}, ensure_ascii=False), flush=True)
            if result['status'] == 'incomplete':
                incomplete += 1
            if result['status'] == 'error':
                failures += 1
                break
    metrics_errors['after'] = snapshot_metrics(metrics_url, a.out / 'metrics_after.prom')
    (a.out / 'metrics_errors.json').write_text(json.dumps(metrics_errors, indent=2) + '\n')
    if not metrics_errors['before'] and not metrics_errors['after']:
        delta = metrics_delta(a.out / 'metrics_before.prom', a.out / 'metrics_after.prom')
        (a.out / 'metrics_delta.json').write_text(json.dumps(delta, indent=2) + '\n')
    summary = {'completed': index + 1, 'requested': len(order), 'failed': failures,
        'incomplete_observability': incomplete, 'metrics_errors': metrics_errors,
        'wall_s': (time.monotonic_ns() - started_ns) / 1e9, 'ended_utc': iso(),
        'status': ('failed' if failures or index + 1 != len(order) else
                   'incomplete' if incomplete or metrics_errors['before'] or metrics_errors['after']
                   else 'complete')}
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if summary['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
