#!/usr/bin/env python3
"""Measure a fresh Qwen4 worker on long.json, including macOS peak physical footprint."""

import argparse
import ctypes
import hashlib
import http.client
import json
import math
import sys

from run import PAYLOADS, request, server


def peak_bytes(router):
    # The router starts its only worker lazily. Read its lifetime high-water mark
    # after generation so even short allocation spikes during startup are counted.
    lib = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
    children = (ctypes.c_int * 8)()
    if lib.proc_listchildpids(router.pid, children, ctypes.sizeof(children)) <= 0:
        raise RuntimeError('No worker found')
    pids = [pid for pid in children if pid > 0]
    if len(pids) != 1 or router.poll() is not None:
        raise RuntimeError('Expected one live worker')
    # sys/resource.h, rusage_info_v4 contains a 16-byte UUID and 35 uint64_t
    # fields. ri_lifetime_max_phys_footprint is at byte offset 240.
    usage = (ctypes.c_uint64 * 37)()
    if lib.proc_pid_rusage(pids[0], 4, ctypes.byref(usage)) != 0:
        raise OSError(ctypes.get_errno(), 'proc_pid_rusage failed')
    if not usage[30] or usage[30] < usage[9]:
        raise RuntimeError('Invalid peak physical footprint')
    return usage[30]


def benchmark(args):
    payload = json.loads((PAYLOADS / 'long.json').read_text(encoding='utf-8'))
    payload['model'] = args.model
    with server(args, stdout=sys.stderr) as router:
        result = request(args.port, '/v1/chat/completions', json.dumps(payload))
        peak = peak_bytes(router)
    t = result['timings']
    text = result['choices'][0]['message']['content']
    if (t['cache_n'] or t.get('draft_n', 0) or t['prompt_n'] <= 0
            or t['predicted_n'] != payload['max_tokens'] or result['choices'][0]['finish_reason'] != 'length'
            or t['prompt_n'] != result['usage']['prompt_tokens']
            or t['predicted_n'] != result['usage']['completion_tokens']
            or not text or '0' * 12 in text):
        raise ValueError('Expected an uncached, non-speculative, complete Qwen4 reply without a zero loop')
    if not all(math.isfinite(t[k]) and t[k] > 0 for k in ('prompt_per_second', 'predicted_per_second')):
        raise ValueError('Invalid server timings')
    return {
        'prompt_tokens': t['prompt_n'],
        'generated_tokens': t['predicted_n'],
        'prefill_tokens_per_second': t['prompt_per_second'],
        'decode_tokens_per_second': t['predicted_per_second'],
        'worker_peak_physical_footprint_bytes': peak,
        'response_sha256': hashlib.sha256(text.encode()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default='./build/bin/moeshift')
    parser.add_argument('--config', help='Optional MoEShift JSON configuration')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--model', default='qwen4-35b-a3b-rco-gsq-iq3-xxs')
    args = parser.parse_args()
    if sys.platform != 'darwin' or not 1 <= args.port <= 65535:
        parser.error('Requires macOS and a port in 1..65535')
    try:
        print(json.dumps(benchmark(args), indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError, http.client.HTTPException) as error:
        sys.exit(f'Benchmark failed: {error}')


if __name__ == '__main__':
    main()
