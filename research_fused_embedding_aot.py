"""Compile fused embedding variants for SM120 without launching a GPU kernel."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

CASES = (
    {'dimension': 384, 'group_size': 32, 'vocab': 30522, 'id_type': 'i64', 'output_type': 'fp32'},
    {'dimension': 384, 'group_size': 32, 'vocab': 30522, 'id_type': 'i64', 'output_type': 'fp16'},
    {'dimension': 384, 'group_size': 32, 'vocab': 512, 'id_type': 'i64', 'output_type': 'fp32'},
    {'dimension': 7, 'group_size': 4, 'vocab': 5, 'id_type': 'i32', 'output_type': 'fp32'},
    {'dimension': 17, 'group_size': 8, 'vocab': 5, 'id_type': 'i64', 'output_type': 'fp32'},
)


def compile_case(case):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from openquant.research_fused_embedding import _packed_embedding_kernel

    dim, group, vocab, dtype, out_type = (case[key] for key in ('dimension', 'group_size', 'vocab', 'id_type', 'output_type'))
    if (not all(isinstance(value, int) and not isinstance(value, bool) and value > 0
                for value in (dim, group, vocab)) or group < 2 or group % 2
            or dtype not in ('i32', 'i64') or out_type not in ('fp16', 'fp32')):
        raise ValueError('invalid compile case')
    padded = triton.cdiv(dim, group) * group
    signature = {'IDS': '*' + dtype, 'PACKED': '*u8', 'SCALES': '*fp32', 'OUTPUT': '*' + out_type,
                 'COUNT': 'i32', **{name: 'constexpr' for name in ('DIM', 'PADDED', 'VOCAB', 'GROUP', 'BLOCK')}}
    constants = {'DIM': dim, 'PADDED': padded, 'VOCAB': vocab, 'GROUP': group, 'BLOCK': 256}
    source = ASTSource(_packed_embedding_kernel, signature, constexprs=constants)
    result = triton.compile(source, target=GPUTarget('cuda', 120, 32), options={'num_warps': 4})
    ptx, cubin = result.asm['ptx'], result.asm['cubin']
    if not ptx or not cubin or result.metadata.arch != 'sm120':
        raise RuntimeError('compiler returned missing or wrong-target artifacts')
    targets = re.findall(r'^\.target\s+(\S+)', ptx, re.MULTILINE)
    if len(targets) != 1:
        raise RuntimeError('PTX does not declare exactly one target')
    return {**case, 'padded_dimension': padded, 'count_type': 'i32 runtime',
            'ptx_declared_target': targets[0],
            'ptx_bytes': len(ptx.encode('utf-8')), 'ptx_sha256': hashlib.sha256(ptx.encode('utf-8')).hexdigest(),
            'cubin_bytes': len(cubin), 'cubin_sha256': hashlib.sha256(cubin).hexdigest(),
            'shared_bytes': result.metadata.shared, 'num_warps': result.metadata.num_warps}


def main():
    # Apply before importing Triton; do not change environment on module import.
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ.pop('TRITON_INTERPRET', None)
    import triton
    from openquant.research_fused_embedding import _packed_embedding_kernel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error('output exists; choose a new path')
    parameters = {item.name: item for item in _packed_embedding_kernel.params}
    if parameters['COUNT'].is_constexpr or not parameters['COUNT'].do_not_specialize:
        raise RuntimeError('token count must be a non-specialized runtime argument')
    report = {'status': 'offline_cuda_compilation_not_gpu_execution', 'target': 'cuda:sm120:warp32',
              'triton_version': triton.__version__, 'cases': [compile_case(case) for case in CASES],
              'limitations': 'Compiler acceptance and binary generation do not establish runtime '
                             'correctness, graph capture, cache reuse, resource usage at runtime, or performance.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report, indent=2))
    print('Report:', output)


if __name__ == '__main__':
    main()
