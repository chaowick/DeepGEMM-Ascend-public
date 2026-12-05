"""构建独立时钟入口或固定版本 DeepEP Host 兼容后端，不启动 NPU 测试。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys

from runtime import cann_command, run_owned

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BACKEND_REVISION = 'f5ea3045ba7f5c181b10f804f1eabd572db7b431'
JIT_REVISION = 'b1221a174422116944f8566287786b54e1ed32f6'
PATCH_SHA256 = '0f9bbd8ddad2d808f6bca3f2590dc1e8a45a0e3a62844132cc93e8b284d33bda'
CLOCK_INPUTS = ['deep_gemm/mega/clock_align.py', 'deep_gemm/mega/timer.py',
                'deep_gemm/include/deep_gemm/clock_align.hpp', 'csrc/jit_kernels/clock_align.hpp',
                'csrc/apis/mega_moe.hpp', 'csrc/backends/hccl.hpp', 'csrc/backends/urma.hpp',
                'csrc/jit/jit.hpp', 'csrc/apis/runtime.hpp', 'csrc/utils/math.hpp']


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(source, *args):
    return subprocess.check_output(['git', '-C', str(source), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component', choices=('clock', 'backend'))
    parser.add_argument('--cann-root', type=Path, required=True, help='CANN 9.3 根目录，无默认值')
    parser.add_argument('--output', type=Path, required=True, help='全新隔离构建目录，无默认值；拒绝覆盖')
    parser.add_argument('--backend-source', type=Path, help='已含固定 DeepJIT 子模块的 DeepEP 源码；backend 必填')
    parser.add_argument('--toolchain-root', type=Path, help='可选 GCC13 Conda 工具链根目录；默认使用系统 CC/CXX')
    parser.add_argument('--timeout', type=int, default=900, help='单条构建命令上限秒数，默认 900')
    args = parser.parse_args()
    assert args.timeout > 0
    if args.component == 'backend' and args.backend_source is None:
        parser.error('backend 要求 --backend-source')
    base, cann = args.output.resolve(), args.cann_root.resolve()
    assert not base.exists(), 'output_already_exists'
    assert (cann / 'set_env.sh').is_file(), 'missing_cann_set_env'
    commit = git(ROOT, 'rev-parse', 'HEAD')
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda signum, frame: sys.exit(128 + signum))
    base.mkdir(parents=True)
    report = dict(status='failed', component=args.component, commit=commit,
                  cann_root=str(cann), full_package_built=False, npu_tests_run=False)
    overrides = dict(PYTHONPATH='', MAX_JOBS='1')
    flags = []
    if args.toolchain_root:
        tool = args.toolchain_root.resolve()
        libdirs = [str(tool / 'lib'), str(Path(sys.prefix) / 'lib'), str(cann / 'lib64'),
                   '/usr/lib64', '/usr/local/Ascend/driver/lib64/driver',
                   '/usr/local/Ascend/driver/lib64/common']
        overrides.update(LD_LIBRARY_PATH=':'.join(libdirs), CPLUS_INCLUDE_PATH=str(tool / 'include'),
                         PATH=str(tool / 'bin') + ':' + str(Path(sys.executable).parent) + ':' + os.environ['PATH'])
        flags = ['--sysroot=/', '-B/usr/lib64/', '-L' + str(tool / 'lib'),
                 '-Wl,-rpath-link,' + ':'.join(libdirs), '-Wl,-rpath,' + ':'.join(libdirs[:3])]
    for variable, default in [('CC', 'cc'), ('CXX', 'c++')]:
        compiler = ([str(args.toolchain_root.resolve() / 'bin' /
                        ('aarch64-conda-linux-gnu-cc' if variable == 'CC' else 'aarch64-conda-linux-gnu-c++'))]
                    if args.toolchain_root else shlex.split(os.environ.get(variable, default)))
        includes = (['-I' + str(cann / 'include'), '-include', str(cann / 'include/hccl/hccl.h'),
                     '-include', str(cann / 'include/hcomm/hcomm_channel.h')]
                    if variable == 'CXX' and args.component == 'backend' else [])
        wrapper = base / (variable.lower() + '.sh')
        wrapper.write_text('#!/bin/sh\nexec ' + shlex.join(compiler + flags + includes) + ' "$@"\n')
        wrapper.chmod(0o755)
        overrides[variable] = str(wrapper)

    def run(command, cwd=base):
        code = run_owned(cann_command(command, cann, overrides), cwd=cwd, timeout=args.timeout)
        assert code == 0, 'build_command_exit_' + str(code)

    try:
        if args.component == 'clock':
            site = base / 'site'
            package = site / 'exp_clock_pr1'
            mega = package / 'mega'
            mega.mkdir(parents=True)
            for name in ('clock_align.py', 'timer.py'):
                shutil.copyfile(ROOT / 'deep_gemm/mega' / name, mega / name)
            (mega / '__init__.py').write_text('')
            (package / '__init__.py').write_text('import torch\nimport torch_npu\nfrom . import _C\n_C.init('
                + repr('clock-ab-' + commit) + ', ' + repr(str(ROOT / 'deep_gemm')) + ')\n')
            shutil.copyfile(HERE / 'clock_binding.cpp', base / 'clock_binding.cpp')
            shutil.copyfile(HERE / 'clock_setup.py', base / 'setup.py')
            overrides['PYTHONPATH'] = str(site)
            run([sys.executable, 'setup.py', '--repo-root', ROOT, '--cann-root', cann,
                 'build_ext', '--build-lib', site, '--build-temp', base / 'objects'])
            run([sys.executable, '-c', 'import exp_clock_pr1; from exp_clock_pr1.mega.clock_align import ClockAlign; '
                 'assert callable(ClockAlign); assert callable(exp_clock_pr1._C._clock_align_sample)'])
            report.update(device_cxx_standard='c++17', host_cxx_standard='c++20',
                          source_files_sha256={name: sha256(ROOT / name) for name in CLOCK_INPUTS},
                          binding_sha256=sha256(base / 'clock_binding.cpp'))
        else:
            original = args.backend_source.resolve()
            assert git(original, 'rev-parse', 'HEAD') == BACKEND_REVISION, 'backend_revision_mismatch'
            assert not git(original, 'status', '--porcelain'), 'backend_source_dirty'
            jit = original / 'third-party/deep_jit'
            assert git(jit, 'rev-parse', 'HEAD') == JIT_REVISION, 'deep_jit_revision_mismatch'
            assert not git(jit, 'status', '--porcelain'), 'deep_jit_source_dirty'
            source = base / 'source'
            run(['git', 'clone', '--no-hardlinks', '--no-checkout', original, source])
            run(['git', 'checkout', '--detach', BACKEND_REVISION], source)
            run(['git', 'clone', '--no-hardlinks', jit, source / 'third-party/deep_jit'])
            run(['git', 'checkout', '--detach', JIT_REVISION], source / 'third-party/deep_jit')
            patch = HERE / 'vendor/hccl_ubmem_host.patch'
            assert sha256(patch) == PATCH_SHA256, 'host_patch_hash_mismatch'
            run(['git', 'apply', '--check', '--unidiff-zero', patch], source)
            run(['git', 'apply', '--unidiff-zero', patch], source)
            changed = {line[3:] for line in subprocess.check_output(
                ['git', '-C', str(source), 'status', '--porcelain'], text=True).splitlines()}
            assert changed == {'csrc/kernels/comm/hcomm.hpp', 'csrc/kernels/comm/hccl_ubmem_context.hpp'}
            device_files = sorted(name for name in git(source, 'ls-files', 'deep_ep/include', 'csrc/kernels').splitlines()
                                  if name != 'csrc/kernels/comm/hcomm.hpp')
            assert all(sha256(source / name) == sha256(original / name) for name in device_files)
            wheels = base / 'wheels'
            wheels.mkdir()
            run([sys.executable, '-m', 'pip', 'wheel', '--no-index', '--no-deps', '--no-build-isolation',
                 '--wheel-dir', wheels, source], source)
            artifacts = list(wheels.glob('*.whl'))
            assert len(artifacts) == 1 and '+local' in artifacts[0].name, 'unexpected_backend_wheel'
            site = base / 'site'
            run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--target', site, artifacts[0]])
            overrides['PYTHONPATH'] = str(site)
            run([sys.executable, '-c', 'import deep_ep; from deep_ep import EPBuffer; '
                 'assert callable(EPBuffer.dispatch) and callable(EPBuffer.combine)'])
            report.update(backend_revision=BACKEND_REVISION, deep_jit_revision=JIT_REVISION,
                          patch_sha256=sha256(patch), device_sources_unchanged=True)
        binaries = list(site.rglob('_C.*.so'))
        assert len(binaries) == 1, 'unexpected_native_binary_count'
        report.update(status='passed', site=str(site), binary_sha256=sha256(binaries[0]))
    finally:
        (base / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
