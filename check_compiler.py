"""Run a real ink window through torch.compile and check the failure boundary."""
from pathlib import Path
import argparse, hashlib, json, os, sys
from unittest.mock import patch
from replay import DATA, check, digest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('src','volume','checkpoint'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--lib',type=Path,action='append',default=[])
    p.add_argument('--dll',type=Path,action='append',default=[])
    a=p.parse_args()
    check(a.volume.is_dir() and digest(a.checkpoint.read_bytes())==DATA['checkpoint_sha256'],'check the volume or model path')
    def offline(event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):raise RuntimeError('offline only')
    sys.addaudithook(offline)
    os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',PYTHONDONTWRITEBYTECODE='1')
    libs=[os.add_dll_directory(str(f.resolve())) for f in a.dll]
    src=a.src.resolve()
    sys.path[:0]=[str(src)]+[str(f.resolve()) for f in a.lib]
    import torch
    import numpy as np
    from vesuvius.ink_detection.inference import infer,inference_runtime as rt
    check(Path(rt.__file__).resolve().is_relative_to(src),'wrong runtime')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    info=DATA['cases']['211']
    z,h,w=info['shape_zyx']
    args=infer.parse_args([str(a.volume),str(a.checkpoint),'unused.tif','--device','cpu','--no-compile',
                           '--roi',*map(str,info['roi'])])
    spec=infer.configure_model(infer.normalize_inference_paths(args))
    model=spec.model.eval()
    idx=infer.select_layer_indices(z,layer_start=None,layer_end=None,output_depth=spec.input_depth,direction='forward')
    rd=infer.FlatPatchReader(input_path=a.volume.resolve(),resolution='0',depth_axis_first=True,height=h,width=w,
            layer_indices=idx,output_depth=spec.input_depth,preprocessing=spec.preprocessing,chunk_cache_size=0)
    blocks=infer.iter_blocks((h,w),128,64,roi_bounds=tuple(info['roi']))
    ds=infer.FlatBlockDataset(reader=rd,blocks=blocks,patch_size=128,preprocessing=spec.preprocessing)
    x=ds[0][0].unsqueeze(0)
    x2=torch.cat([x,ds[1][0].unsqueeze(0)])
    actual_compile=torch.compile
    def wrap(module,backend):
        def call(m,**kw):return actual_compile(m,backend=backend,**kw)
        with patch.object(torch,'compile',call):
            obj,active=rt.maybe_compile_model(module,enabled=True,mode='default')
        check(active,'compilation unavailable')
        return obj
    with torch.inference_mode():
        expected=model(x)
        compiled=wrap(model,'eager')
        actual=compiled(x)
        check(compiled._compiled_model is not None and torch.equal(expected,actual),'Dynamo output or fallback')
        fingerprint=digest(expected.contiguous().numpy().tobytes())
        print('full-model logits equal',fingerprint,flush=True)
        conv=model.model.depth_fusion.features[0]
        calls=[]
        def fail_second(gm,example_inputs,**kwargs):
            calls.append(1)
            if len(calls)>1:raise RuntimeError('intentional backend failure')
            return gm.forward
        module=wrap(conv,fail_second)
        check(torch.equal(module(x),conv(x)) and len(calls)==1,'first compiled graph')
        check(torch.equal(module(x2),conv(x2)) and len(calls)==2 and module._compiled_model is None,'fallback on new shape')
        check(torch.equal(module(x),conv(x)) and len(calls)==2,'must stay eager')
        print('failed second graph once, stayed eager',flush=True)
        from torch._inductor.exc import TritonMissing
        class Throws(torch.nn.Module):
            def __init__(self,exc):
                super().__init__()
                self.exc=exc
                self.count=0
            def forward(self,image):
                self.count+=1
                raise self.exc
        for exc in (TritonMissing(None),ValueError('deliberate error')):
            bad=Throws(exc)
            obj=rt._CompiledWithEagerFallback(conv,bad)
            if isinstance(exc,TritonMissing):
                check(torch.equal(obj(x),conv(x)) and torch.equal(obj(x),conv(x)) and bad.count==1,'Triton fallback')
            else:
                try:obj(x)
                except ValueError as e:check(e is exc and obj._compiled_model is bad,'wrong exception')
                else:raise RuntimeError('silently retried a model error')
        print('Triton and model error checks passed')
if __name__=='__main__':main()
