"""无需 NPU，验证公开启动参数和跨 rank trace 的时钟校验契约。"""
import importlib.util
import csv
import json
import io
import shlex
import sys
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ep64_runner', ROOT / 'scripts/run_megamoe_ep64.py')
runner = importlib.util.module_from_spec(spec)
with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
    spec.loader.exec_module(runner)


class FinishedProcess:
    def poll(self):
        return 0

    def wait(self):
        return 0


class ClockLauncherTests(unittest.TestCase):
    def test_remote_container_wraps_worker_but_not_local_controller(self):
        command = "printf '%s' 'argument with spaces'"
        remote = runner.shell('node1', command, local=False, container='deepep_test')
        self.assertEqual(shlex.split(remote[-1]), ['docker', 'exec', '-i', 'deepep_test', 'bash', '-lc', command])
        self.assertEqual(runner.shell('node0', command, local=True, container='deepep_test'), ['bash', '-lc', command])

    def test_results_are_collected_from_container_paths(self):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode='w:gz') as archive:
            member = tarfile.TarInfo('case001/rank0008_timer.json')
            payload = b'{"metadata":{}}'
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
        with TemporaryDirectory() as directory:
            def receive(command, **kwargs):
                tokens = shlex.split(command[-1])
                self.assertEqual(tokens[:4], ['docker', 'exec', '-i', 'deepep_test'])
                self.assertIn('/container/results/node01', tokens[-1])
                kwargs['stdout'].write(data.getvalue())
            target = Path(directory) / 'node01'
            with patch.object(runner.subprocess, 'run', side_effect=receive):
                runner.collect_container_results('node1', PurePosixPath('/container/results/node01'), target, 'deepep_test')
            self.assertEqual((target / 'case001/rank0008_timer.json').read_bytes(), payload)

    def test_clock_and_timer_are_independent_in_worker_commands(self):
        for timer in (0, 1):
            for clock in (0, 1):
                with self.subTest(timer=timer, clock=clock), TemporaryDirectory() as directory:
                    commands = []
                    def spawn(command, **kwargs):
                        commands.append(command[-1])
                        return FinishedProcess()
                    args = SimpleNamespace(hosts=['node0'], num_processes=8, python='python3',
                        num_tokens=[32], timer=timer, clock=clock, clock_lead_us=200000, measure_timer=False,
                        routing='balanced', env_file=None, port=8361, timeout=60, repo=str(ROOT), worker_container=None)
                    with patch.object(runner.subprocess, 'Popen', side_effect=spawn):
                        runner.launch(args, Path(directory), ROOT)
                    command = commands[0]
                    self.assertIn(f'--clock {clock} --clock-lead-us 200000', command)
                    self.assertEqual('--timer-dir' in command, bool(timer))
                    self.assertEqual('--samples-dir' in command, not timer)

    def test_main_defaults_both_switches_off_and_passes_explicit_values(self):
        for flags, expected in (([], (0, 0)), (['--clock', '1'], (0, 1)),
                                (['--timer', '1'], (1, 0)), (['--timer', '1', '--clock', '1'], (1, 1))):
            with self.subTest(flags=flags), TemporaryDirectory() as directory:
                argv = ['run_megamoe_ep64.py', '--hosts', 'node0', '--output-root', directory, *flags]
                with patch('sys.argv', argv), patch.object(runner, 'launch') as launch, patch.object(runner, 'verify'):
                    runner.main()
                args, output, _ = launch.call_args.args
                self.assertEqual((args.timer, args.clock), expected)
                self.assertEqual(output.parent, Path(directory))

    def test_trace_verifier_requires_alignment_and_common_reference(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            args = SimpleNamespace(hosts=['node0'], num_processes=2, num_tokens=[32], timer=1, clock=1, measure_timer=False)
            case = output / 'node00/case001_bs32_shared1'
            case.mkdir(parents=True)
            def write(rank, reference):
                (case / f'rank{rank:04d}_timer.csv').write_text('raw cycles\n')
                alignment = dict(reference_cycle=reference, release_cycle=reference + 1)
                (case / f'rank{rank:04d}_timer.json').write_text(json.dumps(dict(metadata=dict(clock_alignment=alignment))))
            write(0, 1000)
            write(1, 1000)
            runner.verify(args, output)
            write(1, 2000)
            with self.assertRaisesRegex(RuntimeError, 'reference clocks differ'):
                runner.verify(args, output)
            args.clock = 0
            with self.assertRaisesRegex(RuntimeError, 'Clock disabled'):
                runner.verify(args, output)
            args.clock = 1
            (case / 'rank0001_timer.json').write_text(json.dumps(dict(metadata={})))
            with self.assertRaisesRegex(RuntimeError, 'Missing or invalid clock'):
                runner.verify(args, output)

    def test_kernel_ranges_use_same_iteration_across_ranks(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            case = output / 'node00/case001_bs32_shared1'
            case.mkdir(parents=True)
            for rank in (0, 1):
                with (case / f'rank{rank:04d}_msprof.csv').open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['iteration', 'duration_us'])
                    writer.writerows((iteration + 1, 10 + iteration + rank * 5) for iteration in range(30))
            args = SimpleNamespace(hosts=['node0'], num_processes=2, num_tokens=[32], timer=0,
                                   clock=1, measure_timer=False, clock_lead_us=200000)
            runner.verify(args, output)
            result = json.loads((output / 'kernel_distributions.json').read_text())
            self.assertEqual(result['cases'][0]['all_samples']['count'], 60)
            self.assertEqual(result['cases'][0]['all_samples']['range'], 34)
            self.assertEqual(result['cases'][0]['across_rank_range_per_iteration']['p50'], 5)


if __name__ == '__main__':
    unittest.main()
