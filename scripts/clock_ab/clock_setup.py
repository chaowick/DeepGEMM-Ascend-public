"""独立时钟扩展的 setuptools 配置；由 build.py 调用。"""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--cann-root', type=Path, required=True)
    args, setuptools_args = parser.parse_known_args()
    sys.argv = [sys.argv[0], *setuptools_args]
    import torch
    import torch_npu
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension, BuildExtension

    root, cann = args.repo_root, args.cann_root
    npu = Path(torch_npu.__file__).parent
    setup(name='exp-clock-pr1-harness', version='0.0.0',
          ext_modules=[CppExtension('exp_clock_pr1._C', ['clock_binding.cpp'],
              include_dirs=[str(root), str(cann / 'include'), str(npu / 'include'),
                  str(npu / 'include/third_party/acl/inc'), str(root / 'deep_gemm/include'),
                  str(root / 'third-party/deep-jit/include'), str(root / 'third-party/magic_enum/include')],
              library_dirs=[str(cann / 'lib64'), str(npu / 'lib')],
              libraries=['ascendcl', 'hccl_fwk', 'hccl', 'hcomm', 'torch_npu', 'opapi', 'dl'],
              extra_compile_args=['-std=c++20', '-O3', '-g1', '-fPIC', '-Wno-psabi', '-Wno-deprecated-declarations',
                  '-D_GLIBCXX_USE_CXX11_ABI=' + str(int(torch.compiled_with_cxx11_abi()))],
              extra_link_args=['-Wl,-Bsymbolic-functions'])],
          cmdclass={'build_ext': BuildExtension})


if __name__ == '__main__':
    main()
