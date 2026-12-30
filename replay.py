"""Offline A/B on one public surface volume in two independent source trees."""
import time
START=time.perf_counter()
import argparse, hashlib, json, os, random, subprocess, sys
from pathlib import Path
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
DATA=json.loads((HERE/'cases.json').read_bytes())
OPTIONAL=('torch._dynamo','torch._inductor','timm','torchvision','sympy')
MAPS=('ink.tif','ink_reverse.tif')

def check(ok,msg):
    if not ok:raise RuntimeError(msg)

def digest(b):return hashlib.sha256(b).hexdigest()

def save(path,obj):
    with path.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2)

def child(config):
    case=DATA['cases'][config['case']]
    tree=Path(config['src']).resolve()
    output=Path(config['save']).resolve()
    def offline(event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):
            raise RuntimeError('offline run')
    sys.addaudithook(offline)
    for name in ('TEMP','TMP','TMPDIR','TORCH_HOME','HF_HOME','XDG_CACHE_HOME','TORCHINDUCTOR_CACHE_DIR'):
        os.environ[name]=str(output)
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',
                      OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    libs=[os.add_dll_directory(p) for p in config['dll']]
    sys.path[:0]=[str(tree)]+config['libs']
    if config['guard']:
        class Strict:
            def find_spec(self,name,path=None,target=None):
                if name in OPTIONAL:raise ImportError('Optional import blocked: '+name)
        sys.meta_path.insert(0,Strict())
    import torch
    import numpy as np
    from vesuvius.ink_detection.inference import infer
    timings={'imports':time.perf_counter()-START}
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    args=[config['volume'],config['checkpoint'],str(output/'ink.tif'),'--device','cpu','--direction','both',
          '--no-compile','--num-workers','0','--batch-size','1']
    if case['roi']:args+=['--roi',*map(str,case['roi'])]
    # No on-disk accumulation or removal, even of an empty temp directory.
    sentinel=output/'unused'
    def skip(path,**kwargs):check(Path(path)==sentinel and not sentinel.exists(),'unexpected temp path')
    def no_zarr(*args,**kwargs):raise RuntimeError('requires in-memory accumulation')
    infer.tempfile=SimpleNamespace(mkdtemp=lambda **kwargs:str(sentinel))
    infer.shutil=SimpleNamespace(rmtree=skip)
    infer.open_temp_zarr_array=no_zarr
    run=infer.run_block_inference
    write=infer.write_output_tiff
    sums={}
    def start(*args,**kwargs):
        timings.setdefault('ready',time.perf_counter()-START)
        return run(*args,**kwargs)
    def record(prob,weight,path,tile):
        check(path.parent==output and path.name in MAPS and not path.exists(),'unexpected output')
        check(prob.dtype==weight.dtype==np.float32 and prob.shape==weight.shape,'FP32 buffers expected')
        write(prob,weight,path,tile)
        timings.setdefault('first',time.perf_counter()-START)
        sums[path.name]=[digest(memoryview(prob)),digest(memoryview(weight))]
    infer.run_block_inference=start
    infer.write_output_tiff=record
    check(infer.main(args)==0 and tuple(sums)==MAPS and 'ready' in timings,'inference incomplete')
    timings['end']=time.perf_counter()-START
    files={}
    for module in ['vesuvius.ink_detection.inference.infer','vesuvius.ink_detection.inference.inference_runtime',
                   'vesuvius.models.build.build_network_from_config']:
        p=Path(sys.modules[module].__file__).resolve()
        check(p==tree/(module.replace('.','/')+'.py'),'wrong source tree '+module)
        files[module]=digest(p.read_bytes())
    loaded=[s for s in OPTIONAL if s in sys.modules]
    if config['guard']:check(not loaded,'guard failed')
    print('EVIDENCE '+json.dumps(dict(timings=timings,loaded=loaded,sums=sums,modules=files,
        python=sys.version.split()[0],torch=torch.__version__,numpy=np.__version__)),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('before','after','volume','checkpoint','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--case',required=True,choices=DATA['cases'])
    parser.add_argument('--order',nargs='+',choices=('AB','BA'),default=['AB','BA','AB','BA'])
    parser.add_argument('--guard-only',action='store_true',help='require B to run without the five optional imports')
    parser.add_argument('--lib',action='append',default=[],type=Path)
    parser.add_argument('--dll',action='append',default=[],type=Path)
    a=parser.parse_args()
    root=a.out.resolve()
    trees={'A':a.before.resolve(),'B':a.after.resolve()}
    case=DATA['cases'][a.case]
    check(a.volume.is_dir() and not root.is_relative_to(a.volume.resolve()),'separate local input and output required')
    check(trees['A']!=trees['B'] and all((t/'vesuvius/ink_detection/inference/infer.py').is_file() for t in trees.values()),'two source roots required')
    check(digest(a.checkpoint.read_bytes())==DATA['checkpoint_sha256'],'wrong model')
    root.mkdir(parents=True,exist_ok=False)
    cmd=[sys.executable,'-I','-B','-X','utf8']
    if sys.flags.no_site:cmd+=['-S']
    if sys.pycache_prefix:cmd+=['-X','pycache_prefix='+sys.pycache_prefix]
    results=[]
    for pair,order in enumerate(['B'] if a.guard_only else a.order):
        r={'case':a.case,'order':order,'pair':pair}
        for arm in order:
            folder=root/(str(pair)+arm)
            folder.mkdir()
            cfg=dict(case=a.case,src=str(trees[arm]),volume=str(a.volume.resolve()),checkpoint=str(a.checkpoint.resolve()),
                     save=str(folder),libs=[str(p.resolve()) for p in a.lib],dll=[str(p.resolve()) for p in a.dll],guard=a.guard_only)
            t0=time.perf_counter()
            proc=subprocess.run(cmd+[str(Path(__file__).resolve()),'_child',json.dumps(cfg)],cwd=folder,
                                capture_output=True,text=True,encoding='utf-8',timeout=360)
            wall=time.perf_counter()-t0
            check(proc.returncode==0,proc.stderr[-2400:]+'\n'+proc.stdout[-400:])
            e=json.loads(proc.stdout.rsplit('EVIDENCE ',1)[1])
            e['wall']=wall
            e['tiff']={}
            e['metadata']={}
            for name in MAPS:
                e['tiff'][name]=digest((folder/name).read_bytes())
                side=folder/(name+'.roi.json')
                if case['roi']:
                    obj=json.loads(side.read_bytes())
                    check(Path(obj.pop('input')).resolve()==a.volume.resolve(),'wrong input')
                    check(obj['roi_row_start_stop_col_start_stop']==case['roi'] and obj['parent_grid_retained'],'wrong ROI')
                    e['metadata'][name]=obj
                else:check(not side.exists(),'unexpected sidecar')
            e['matches_archive']=e['tiff']==case['archived_tiff_sha256']
            save(folder/'measurement.json',e)
            r[arm]=e
            print(a.case,pair,arm,'first %.3f s, total %.3f s'%(e['timings']['first'],wall),
                  'archive',e['matches_archive'],'imports',e['loaded'],flush=True)
        if not a.guard_only:
            for key in ('sums','tiff','metadata'):
                check(r['A'][key]==r['B'][key],key+' mismatch')
            check(r['A']['modules']!=r['B']['modules'],'source trees identical')
            r['seconds_saved']=r['A']['wall']-r['B']['wall']
            r['percent_saved']=100*r['seconds_saved']/r['A']['wall']
        results.append(r)
    save(root/'runs.json',results)
    print('A/B verified' if not a.guard_only else 'guard passed')
if __name__=='__main__':
    if sys.argv[1:2]==['_child']:child(json.loads(sys.argv[2]))
    else:main()
