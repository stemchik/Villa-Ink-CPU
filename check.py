"""Recompute the reported comparisons with the Python standard library."""
import json, hashlib
from statistics import median,mean
from pathlib import Path

root=Path(__file__).resolve().parent
def require(ok,message):
    if not ok:raise ValueError(message)
def read(name):return json.loads((root/name).read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if (root/'SHA256SUMS').exists():
    for l in (root/'SHA256SUMS').read_text().splitlines():
        sha,filename=l.split('  ',1)
        require(Path(filename).name==filename and sha==digest(root/filename),'file mismatch '+filename)
data=read('measurements.json')
cases=read('cases.json')['cases']
require(data['patch_sha256']==digest(root/'first-map.patch'),'patch mismatch')
pairs=data['records']
require(len(pairs)==22,'unexpected number of runs')
primary=[r for r in pairs if r['series']=='primary']
require(len(primary)==16,'wrong primary size')
count=0
wins=0
passed=0
for r in pairs:
    k=r['case']
    for arm in r['order']:
        end=r[arm]
        count+=len(end['tiff'])
        require(end['tiff']==cases[k]['archived_tiff_sha256'],'TIFF mismatch '+k)
        require(set(end['sums'])==set(end['tiff']) and all(len(v)==2 and all(len(s)==64 for s in v) for v in end['sums'].values()),'bad FP32 digests')
        require(0<end['ready']<end['first']<end['wall'],'timing order')
        require((not end['loaded'])==(arm=='B'),'unexpected imports')
    if r['series']=='guard':
        require(r['order']=='B' and k=='139','guard record')
        continue
    require(r['order'] in ('AB','BA') and r['A']['sums']==r['B']['sums'],'FP32 mismatch')
    r['delta']=r['A']['wall']-r['B']['wall']
    r['first_delta']=r['A']['first']-r['B']['first']
    r['saving']=100*r['delta']/r['A']['wall']
    if r['series']=='primary':wins+=int(r['delta']>0)
    else:print(r['series'],k,r['order'],'%+.3f s saved, %+.2f%%'%(r['delta'],r['saving']))
for k in ['139','841','306B','1447']:
    group=[r for r in primary if r['case']==k]
    require(sorted(r['order'] for r in group)==['AB','AB','BA','BA'],'unbalanced '+k)
    d,p,first=[median(r[key] for r in group) for key in ('delta','saving','first_delta')]
    passed+=int(d>=1 and p>=10)
    print('PHerc.',k,'median %.3f s saved (%.2f%%), first TIFF %.3f s earlier'%(d,p,first))
require(passed>=3 and next(r['saving'] for r in pairs if r['series']=='size check')>=-5,'pilot gate')
print(wins,'of 16 primary pairs faster,',passed,'of 4 primary regions pass')
require(count==86,'wrong number of TIFFs')
runs=data['startup']
require([r['arm'] for r in runs]==list('ARNBBNRA') and len({r['logits'] for r in runs})==1,'startup check')
for key in 'ARNB':
    match=[r for r in runs if r['arm']==key]
    print(key,'%.3f s, %.1f MiB private committed'%(mean(r['seconds'] for r in match),mean(r['private_bytes'] for r in match)/2**20))
print(count,'TIFF hashes agree with recorded references. Re-run replay.py to generate fresh output.')
