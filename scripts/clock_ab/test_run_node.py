"""验证启动参数只影响本轮子进程，未显式开启的配置保持关闭。"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_node


class RunNodeTest(unittest.TestCase):
    def launch(self, extra=()):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'cann').mkdir()
            (root / 'cann/set_env.sh').write_text('')
            (root / 'clock/exp_clock_pr1').mkdir(parents=True)
            (root / 'backend/deep_ep').mkdir(parents=True)
            args = ['run_node.py', '--nnodes', '2', '--node-rank', '1', '--master', 'rank0',
                    '--run-id', 'test-run', '--output', str(root / 'output'),
                    '--cann-root', str(root / 'cann'), '--clock-site', str(root / 'clock'),
                    '--backend-site', str(root / 'backend'), *extra]
            before = dict(os.environ)
            with patch('sys.argv', args), patch.object(run_node, 'run_owned', return_value=0) as run, \
                    patch.object(run_node.signal, 'signal'):
                with self.assertRaises(SystemExit) as result:
                    run_node.main()
                self.assertEqual(result.exception.code, 0)
            self.assertEqual(dict(os.environ), before)
            self.assertEqual(json.loads((root / 'output/node-result.json').read_text())['status'], 'passed')
            return run.call_args.args[0]

    def test_optional_settings_stay_disabled(self):
        command = self.launch()
        self.assertFalse(any(value.startswith('HCCL_NPU_SOCKET_PORT_RANGE=') for value in command))
        self.assertNotIn('--profile-kernels', command)
        self.assertIn('--allow-ep16', command)
        self.assertIn('--max-restarts=0', command)

    def test_explicit_port_range_is_in_child_environment(self):
        command = self.launch(['--hccl-npu-socket-port-range', '31000-31127', '--profile-kernels'])
        self.assertIn('HCCL_NPU_SOCKET_PORT_RANGE=31000-31127', command)
        self.assertIn('--profile-kernels', command)

    def test_reject_invalid_port_ranges(self):
        for value in ('16666', '31127-31000', '1-2', '31000-99999', '31000-31127;echo bad'):
            with self.assertRaises(Exception):
                run_node.port_range(value)


if __name__ == '__main__':
    unittest.main()
