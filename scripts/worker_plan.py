#!/usr/bin/env python3
"""Generate one camera worker per observed NUMA node without assuming CPU numbering."""

import argparse
import json
import os
from pathlib import Path

from inventory import topology
from run_record import atomic_json
from sweep import selected_cpus


PLACEMENT_KEYS = {'cpus', 'numa_node', 'threads', 'sources', 'capture_cpus', 'inference_sessions'}


def place(config, rows, threads=4, smt_limit=1, max_workers=4, capture_cpus=0, workers_per_node=1, shards=1, sessions=1):
    """By default one worker per NUMA node; workers_per_node packs several disjoint workers on each node. Input workers that set different model keys form separate groups;
    nodes are dealt to the groups round-robin so each model keeps its own nodes (one group = old behavior)."""
    if min(threads, smt_limit, max_workers, workers_per_node, shards, sessions) < 1 or capture_cpus < 0:
        raise ValueError('threads, smt_limit and max_workers must be positive; capture_cpus cannot be negative')
    sources = [source for worker in config['workers'] for source in worker['sources']]
    if not sources or len({source['id'] for source in sources}) != len(sources):
        raise ValueError('Provide globally unique camera sources in the input config')
    groups = {}
    for worker in config['workers']:
        keys = {key: value for key, value in worker.items() if key not in PLACEMENT_KEYS}
        group = groups.setdefault(json.dumps(keys, sort_keys=True), {'keys': keys, 'sources': []})
        group['sources'] += worker['sources']
    if shards > 1:
        # Each camera becomes `shards` entries that keep every shards-th frame; they are dealt to different workers below.
        for group in groups.values():
            group['sources'] = [dict(source, id=f"{source['id']}-s{offset}", frame_stride=shards, frame_offset=offset)
                                for source in group['sources'] for offset in range(shards)]
    pools = {}
    for row in selected_cpus(rows, smt_limit):
        if row['node'] is not None:
            pools.setdefault(row['node'], []).append(row['cpu'])
    compute = threads * sessions            # CPUs running inference in one worker
    per_worker = compute + capture_cpus
    nodes = [(node, cpus) for node, cpus in sorted(pools.items()) if len(cpus) >= per_worker * workers_per_node]
    if not nodes:
        raise ValueError('No observed NUMA node has enough allowed CPUs; reduce threads or inspect topology')
    if len(groups) > len(nodes):
        raise ValueError('More model groups than usable NUMA nodes; reduce groups or threads')
    workers = []
    for index, group in enumerate(groups.values()):
        # Slot k of every node before slot k+1, so a small max_workers still spreads across nodes first.
        slots = [(node, sorted(cpus)[slot * per_worker:(slot + 1) * per_worker])
                 for slot in range(workers_per_node) for node, cpus in nodes[index::len(groups)]]
        mine = [{**group['keys'], 'cpus': block[:compute], 'numa_node': node, 'threads': threads,
                 'sources': [], **({'inference_sessions': sessions} if sessions > 1 else {}),
                 **({'capture_cpus': block[compute:]} if capture_cpus else {})}
                for node, block in slots]
        mine = mine[:min(max_workers, len(group['sources']))]
        if shards > len(mine):
            raise ValueError(f'{shards} shards need at least {shards} workers; only {len(mine)} fit (raise max_workers/workers_per_node or lower threads)')
        for position, source in enumerate(sorted(group['sources'], key=lambda source: source['id'])):
            mine[position % len(mine)]['sources'].append(source)
        workers += mine
    return dict(config, workers=workers,
                placement={'smt_limit': smt_limit, 'threads_per_worker': threads, 'capture_cpus_per_worker': capture_cpus, 'workers_per_node': workers_per_node, 'shards_per_camera': shards, 'inference_sessions_per_worker': sessions,
                           'topology': rows, 'policy': 'workers_per_node workers per observed NUMA node; disjoint masks; '
                                                       'model groups get separate nodes'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--smt-limit', type=int, default=1)
    parser.add_argument('--max-workers', type=int, default=4)
    parser.add_argument('--workers-per-node', type=int, default=1,
                        help='pack this many disjoint workers on each NUMA node (each needs threads + capture CPUs)')
    parser.add_argument('--sessions', type=int, default=1,
                        help='inference sessions per worker sharing one camera connection (each uses --threads CPUs)')
    parser.add_argument('--shards', type=int, default=1,
                        help='split each camera across N workers (each keeps every Nth frame): more frames per second for one camera')
    parser.add_argument('--capture-cpus', type=int, default=0,
                        help='reserve N extra CPUs per worker (same NUMA node) for video decode; 0 keeps decode on the inference CPUs')
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        raise FileExistsError('Use a new config file to preserve the previous placement')
    result = place(json.loads(Path(args.config).read_text()), topology(),
                   args.threads, args.smt_limit, args.max_workers, args.capture_cpus, args.workers_per_node, args.shards, args.sessions)
    # A generated config may contain live camera credentials; retain owner-only access.
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    atomic_json(path, result)
    path.chmod(0o600)
    print(f'{len(result["workers"])} worker(s) planned in {path}')


if __name__ == '__main__':
    main()
