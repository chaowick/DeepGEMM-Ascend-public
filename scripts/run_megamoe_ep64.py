"""Launch the Flash LL benchmark from node 0 and collect every rank's results there."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
from pathlib import PurePosixPath
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tarfile
import tempfile
from clock_ab.dispatch_distributions import distribution


HOSTS = ['141.61.54.180', '141.61.54.176', '141.61.54.172', '141.61.54.168',
         '141.61.54.220', '141.61.54.216', '141.61.54.212', '141.61.54.208']
SSH_OPTIONS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
               '-o', 'StrictHostKeyChecking=accept-new']


def shell(host, command, *, local, container=None):
    if local:
        return ['bash', '-lc', command]
    if container:
        return ['ssh', *SSH_OPTIONS, host,
                shlex.join(['docker', 'exec', '-i', container, 'bash', '-lc', command])]
    return ['ssh', *SSH_OPTIONS, host,
            shlex.join(['bash', '-lc', command])]


def code_shell(host, command, action, snapshot, *, local=False, container=None):
    if not local and container is None and os.environ.get('MEGAMOE_EP64_RESTRICTED_SSH') == '1':
        return ['ssh', *SSH_OPTIONS, host, shlex.join([f'ep64-code-{action}', snapshot.name])]
    return shell(host, command, local=local, container=container)


def collect_container_results(host, stage, destination, container):
    """从 worker 容器收集结果；容器路径无需与宿主路径相同。"""
    command = shlex.join(['tar', '-czf', '-', '-C', str(stage), '.'])
    with tempfile.TemporaryFile(dir=destination.parent) as incoming:
        subprocess.run(shell(host, command, local=False, container=container),
                       stdout=incoming, check=True, timeout=180)
        incoming.seek(0)
        destination.mkdir()
        with tarfile.open(fileobj=incoming, mode='r:gz') as archive:
            for member in archive:
                relative = PurePosixPath(member.name)
                if relative.is_absolute() or '..' in relative.parts or not (member.isdir() or member.isfile()):
                    raise RuntimeError('Unsafe worker result archive member')
                target = destination.joinpath(*relative.parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as source, target.open('xb') as output:
                        shutil.copyfileobj(source, output)


def prepare_code(args, output):
    repo = Path(args.repo)
    revision = subprocess.check_output(['git', '-C', args.repo, 'rev-parse', '--verify', 'HEAD^{commit}'],
                                       text=True).strip()
    package = shlex.join(['bash', str(repo / 'scripts/package_megamoe_run.sh'), args.repo, revision, args.python])
    if args.env_file:
        package = f'source {shlex.quote(args.env_file)} && {package}'
    log = output / 'package.log'
    print(f'Preparing {revision[:12]} on node 0; build log: {log}', flush=True)
    with log.open('w') as f:
        rc = subprocess.run(shell(args.hosts[0], package, local=True), stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f'Could not package {revision} on node 0; see {log}')
    snapshot = Path(log.read_text().splitlines()[-1])
    archive = Path(f'{snapshot}.tar.gz')
    if snapshot.parent != repo / '.megamoe-runs/code' or not archive.is_file():
        raise RuntimeError(f'Missing packaged snapshot for {revision}; see {log}')

    def sync(host):
        target = shlex.quote(str(snapshot))
        probe = subprocess.run(code_shell(host, f'test -d {target}', 'exists', snapshot,
                                         container=args.worker_container)).returncode
        if probe == 0:
            return host, 'cached'
        if probe != 1:
            raise RuntimeError(f'Could not check code on {host} (SSH exit {probe})')
        # Publish only a complete archive. Concurrent controllers may share this filesystem.
        install = '\n'.join(['set -eu', f'mkdir -p {shlex.quote(str(snapshot.parent))}',
                             f'tmp=$(mktemp -d {shlex.quote(str(snapshot.parent / ".receive.XXXXXXXX"))})',
                             """trap 'rm -rf -- "$tmp"' EXIT""", 'tar -xzf - -C "$tmp"',
                             f'mv -T "$tmp" {target} || test -d {target}'])
        with archive.open('rb') as f:
            subprocess.run(code_shell(host, install, 'receive', snapshot, container=args.worker_container), stdin=f, check=True)
        return host, 'synced'

    with ThreadPoolExecutor(max_workers=len(args.hosts)) as pool:
        states = dict(pool.map(sync, args.hosts[1:]))
        # Catch a worker ABI/environment mismatch before any rank enters the collective.
        check_import = ('import pathlib, deep_gemm; '
                        'assert pathlib.Path(deep_gemm._C.__file__).resolve().parent == pathlib.Path.cwd() / "deep_gemm"')
        check = (f'cd {shlex.quote(str(snapshot))} && ' + 'export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" && '
                 + shlex.join([args.python, '-c', check_import]))
        if args.env_file:
            check = f'source {shlex.quote(args.env_file)} && {check}'

        def verify_node(item):
            node, host = item
            log = output / f'node{node:02d}_import.log'
            with log.open('w') as f:
                rc = subprocess.run(code_shell(host, check, 'import', snapshot, local=node == 0,
                                              container=args.worker_container),
                                    stdout=f, stderr=subprocess.STDOUT).returncode
            if rc:
                raise RuntimeError(f'{host} could not import packaged DeepGEMM; see {log}')
        list(pool.map(verify_node, enumerate(args.hosts)))
    (output / 'code_sync.json').write_text(json.dumps(
        dict(commit=revision, snapshot=snapshot.name, nodes={args.hosts[0]: 'source', **states}), indent=2) + '\n')
    for host, state in states.items():
        print(f'{host}: {state} {revision[:12]}', flush=True)
    return snapshot


def launch(args, output, code):
    # Stage by node even on shared filesystems. Pull from successful workers over SSH.
    jobs = {}
    stages = {}
    logs = []
    try:
        for node, host in enumerate(args.hosts):
            stage = (output / f'node{node:02d}' if node == 0 else
                     Path(args.repo) / '.megamoe-runs' / output.name / f'node{node:02d}')
            stages[node] = stage
            test = [args.python, 'tests/test_mega_moe.py', '--num-processes', str(args.num_processes),
                    '--hidden', '5120', '--intermediate-hidden', '2304', '--num-experts', '384',
                    '--num-topk', '6', '--num-shared-experts', '1', '--activation-clamp', '10',
                    '--routing', args.routing, '--low-latency', '1', '--skip-baseline',
                    '--num-tokens', *map(str, args.num_tokens)]
            if args.timer:
                test += ['--timer-dir', str(stage)]
                if args.measure_timer:
                    test += ['--profile-timer', '--samples-dir', str(stage)]
                else:
                    test += ['--skip-prof']
            else:
                test += ['--samples-dir', str(stage)]
            test += ['--clock', str(args.clock), '--clock-lead-us', str(args.clock_lead_us)]
            env = ['env', f'MASTER_ADDR={args.hosts[0]}', f'MASTER_PORT={args.port}',
                   f'WORLD_SIZE={len(args.hosts)}', f'RANK={node}', 'EP_DISABLE_BARRIER_PROFILING=0']
            setup = []
            if args.env_file:
                setup.append(f'source {shlex.quote(args.env_file)}')
            setup += [f'cd {shlex.quote(str(code))}',
                      'if compgen -G "deep_gemm/_C*.so" >/dev/null; then export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"; fi',
                      'mkdir -p ' + shlex.quote(str(stage.parent)),
                      'mkdir ' + shlex.quote(str(stage))]
            # Each node has a private process group and a time limit even on SSH loss.
            pidfile = shlex.quote(str(stage / 'worker.pid'))
            setup += [f'setsid timeout -k 20s {args.timeout}s {shlex.join(env + test)} & child=$!',
                      f'echo "$child" > {pidfile}', 'wait "$child"', f'rm -f {pidfile}']
            command = 'set -e\n' + '\n'.join(setup)
            log = (output / f'node{node:02d}.log').open('wb')
            logs.append(log)
            jobs[node] = subprocess.Popen(shell(host, command, local=node == 0, container=args.worker_container),
                                          stdout=log, stderr=subprocess.STDOUT)
        pending = set(jobs)
        while pending:
            for node in list(pending):
                rc = jobs[node].poll()
                if rc is not None:
                    if rc:
                        raise RuntimeError(f'node {node} ({args.hosts[node]}) exited {rc}; see {output}/node{node:02d}.log')
                    pending.remove(node)
            if pending:
                time.sleep(1)
        for node, host in enumerate(args.hosts[1:], 1):
            if args.worker_container:
                collect_container_results(host, stages[node], output / f'node{node:02d}', args.worker_container)
            else:
                subprocess.run(['scp', '-r', *SSH_OPTIONS,
                                f'{host}:{stages[node]}', str(output / f'node{node:02d}')], check=True)
    finally:
        for node, job in jobs.items():
            if job.poll() is None:
                pidfile = shlex.quote(str(stages[node] / 'worker.pid'))
                cmd = f'if read -r p < {pidfile}; then kill -TERM -- "-$p" 2>/dev/null || true; fi'
                try:
                    subprocess.run(shell(args.hosts[node], cmd, local=node == 0, container=args.worker_container),
                                   timeout=15, check=False)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                if job.poll() is None:
                    job.terminate()
        for job in jobs.values():
            job.wait()
        for log in logs:
            log.close()


def verify(args, output):
    world = len(args.hosts) * args.num_processes
    summary = []
    distributions = []
    for case, bs in enumerate(args.num_tokens, 1):
        maxima = [0.] * 30
        per_iteration = [[] for _ in range(30)]
        reference_cycles = set()
        for rank in range(world):
            directory = output / f'node{rank // args.num_processes:02d}' / f'case{case:03d}_bs{bs}_shared1'
            if args.timer:
                for ext in ('csv', 'json'):
                    path = directory / f'rank{rank:04d}_timer.{ext}'
                    if path.stat().st_size == 0:
                        raise RuntimeError(f'Empty trace: {path}')
                trace = json.loads((directory / f'rank{rank:04d}_timer.json').read_text())
                alignment = trace['metadata'].get('clock_alignment')
                if args.clock:
                    if not alignment or alignment.get('release_cycle', 0) < alignment['reference_cycle']:
                        raise RuntimeError(f'Missing or invalid clock release metadata for rank {rank}')
                    reference_cycles.add(alignment['reference_cycle'])
                elif alignment is not None:
                    raise RuntimeError(f'Clock disabled but aligned trace found for rank {rank}')
                if not args.measure_timer:
                    continue
            path = directory / f'rank{rank:04d}_msprof.csv'
            with path.open(newline='') as f:
                rows = list(csv.DictReader(f))
            if [int(row['iteration']) for row in rows] != list(range(1, 31)):
                raise RuntimeError(f'Expected 30 ordered launches in {path}')
            for i, row in enumerate(rows):
                us = float(row['duration_us'])
                if not math.isfinite(us) or us <= 0:
                    raise RuntimeError(f'Invalid duration in {path}, iteration {i+1}')
                maxima[i] = max(maxima[i], us)
                per_iteration[i].append(us)
        if args.timer and args.clock and len(reference_cycles) != 1:
            raise RuntimeError(f'Rank reference clocks differ in case {case}')
        if not args.timer or args.measure_timer:
            ordered = sorted(maxima)
            # Linear interpolation over the 30 per-iteration slowest ranks.
            def percentile(q):
                x = q * (len(ordered) - 1)
                return ordered[math.floor(x)] + (x % 1) * (ordered[math.ceil(x)] - ordered[math.floor(x)])
            summary.append([bs, world, len(maxima), *(percentile(q) for q in (.50, .95, .99))])
            distributions.append(dict(tokens_per_rank=bs, ranks=world,
                all_samples=distribution([value for iteration in per_iteration for value in iteration]),
                across_rank_range_per_iteration=distribution([max(values)-min(values) for values in per_iteration]),
                across_rank_max_per_iteration=distribution(maxima)))
    if summary:
        with (output / 'rank_max_percentiles.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['tokens_per_rank', 'ranks', 'iterations', 'p50_us', 'p95_us', 'p99_us'])
            writer.writerows(summary)
        (output / 'kernel_distributions.json').write_text(json.dumps(dict(
            clock=args.clock, timer=args.timer, timer_in_profile=bool(args.timer and args.measure_timer),
            clock_lead_us=args.clock_lead_us, iterations=30,
            scope='mega_moe_impl kernel duration; calibration and lead excluded',
            cases=distributions), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timer', type=int, choices=[0, 1], default=0,
                        help='0: 30 uninstrumented msprof launches; 1: trace the 11th timer-on launch per case')
    parser.add_argument('--clock', type=int, choices=(0, 1), default=0,
                        help='独立时钟对齐开关：0 关闭、1 开启，默认 0；不改变 --timer')
    parser.add_argument('--measure-timer', action='store_true',
                        help='在 --timer 1 时额外采集 30 次 timer-on kernel 耗时用于开销对比，默认关闭')
    parser.add_argument('--clock-lead-us', type=int, default=200_000,
                        help='时钟定时放行提前量，单位 us，默认 %(default)s')
    parser.add_argument('--output-root', type=Path, default=Path.cwd(),
                        help='日志和 results 的父目录，默认当前目录；容器内请指定宿主机映射目录')
    parser.add_argument('--worker-container',
                        help='远端 worker 在指定的现有 Docker 容器中执行；node 0 应已在该容器内，默认不使用 Docker')
    parser.add_argument('--hosts', nargs='+', default=HOSTS, help='node 0 (this machine) first, then SSH hosts')
    parser.add_argument('--num-processes', type=int, default=8, help='NPUs per node')
    parser.add_argument('--num-tokens', nargs='+', type=int, default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument('--routing', choices=['balanced', 'uniform', 'skew'], default='balanced')
    parser.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]), help='same absolute checkout path on every node')
    parser.add_argument('--env-file', help='absolute shell environment file available on every node')
    parser.add_argument('--python', default='python3', help='worker interpreter after environment setup')
    parser.add_argument('--port', type=int, default=8361)
    parser.add_argument('--timeout', type=int, default=3600, help='worker timeout in seconds')
    args = parser.parse_args()
    if (len(set(args.hosts)) != len(args.hosts) or args.num_processes < 1 or args.timeout <= 0 or
            not 0 < args.port < 65536 or any(not 0 < bs <= 4096 for bs in args.num_tokens) or
            384 % (len(args.hosts) * args.num_processes) or not Path(args.repo).is_absolute() or
            not 1_000 <= args.clock_lead_us <= 10_000_000 or not args.output_root.is_absolute() or
            (args.measure_timer and not args.timer) or
            (args.worker_container and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.worker_container) is None)):
        parser.error('check host list, EP size, token count, port, timeout and absolute repo path')
    # Stop peer workers if the controller receives SIGTERM as well as Ctrl-C.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    prefix = f'megamoe_ep{len(args.hosts) * args.num_processes}_timer{args.timer}_clock{args.clock}'
    timestamp = time.strftime('%m%d%H%M')
    attempt = 1
    while True:
        repeat = '' if attempt == 1 else f'_run{attempt}'
        output = args.output_root / f'{prefix}{repeat}_{timestamp}'
        try:
            output.mkdir()
            break
        except FileExistsError:
            attempt += 1
    (output / 'config.json').write_text(json.dumps(vars(args), indent=2, default=str) + '\n')
    print(output, flush=True)
    code = prepare_code(args, output) if len(args.hosts) > 1 else Path(args.repo)
    launch(args, output, code)
    verify(args, output)
    print(f'All rank results verified in {output}', flush=True)


if __name__ == '__main__':
    main()
