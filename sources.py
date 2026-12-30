"""Check the tested Python subset in two source trees, using Git's LF convention."""
from pathlib import Path
import sys, json, hashlib
root=Path(__file__).resolve().parent
def oid(file):
    body=file.read_bytes().replace(b'\r\n',b'\n')
    compile(body,file.name,'exec')
    return hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()

def main(before,after):
    original=json.loads((root/'upstream-blobs.json').read_bytes())
    changed=json.loads((root/'measurements.json').read_bytes())['source_ids']
    if before.resolve()==after.resolve():raise ValueError('two distinct source trees required')
    for filename in sorted(set(original)|set(changed)):
        rel=Path(filename).relative_to('vesuvius/src')
        a=before/rel
        b=after/rel
        old=original.get(filename)
        new=changed[filename]['after_git_lf'] if filename in changed else old
        if not old:
            if a.exists():raise ValueError('expected new module '+str(a))
        elif oid(a)!=old:raise ValueError('upstream mismatch '+str(a))
        if oid(b)!=new:raise ValueError('patched mismatch '+str(b))
    print(len(original),'upstream Python modules and',len(set(original)|set(changed)),'patched modules match')
if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('python sources.py BEFORE/vesuvius/src AFTER/vesuvius/src')
    main(*map(Path,sys.argv[1:]))
