"""Packaging-only correction after lock. Include the historical unit test fixture."""
from .common import *
from .audit import history
import zipfile,subprocess,sys,tempfile
def main():
    assert history()==read(R/"history.json")
    original=read(R/"MANIFEST.json")
    check({k:v for k,v in original.items() if not k.endswith(".md")})
    files=set(map(Path,original))
    files.add(Path("configs/pilot.json"))
    files.update(p for p in R.iterdir() if p.is_file() and p.name!="MANIFEST.json" and not p.name.startswith("ROUND4_REVIEW"))
    d=hashes(files)
    assert sum(p.endswith("step_000000.pt") for p in d)==37
    assert sum(p.endswith("step_020000.pt") for p in d)==25
    assert sum(p.endswith(".pt") for p in d)==62
    assert set(read(R/"FINAL_EVALUATION_LOCK.json")["sources"])<=d.keys()
    dump("MANIFEST.json",d)
    archive=R/"ROUND4_REVIEW.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in [*d,"round4/MANIFEST.json"]: z.write(p,p)
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=R) as tmp:
        assert z.testzip() is None and len(z.namelist())==len(d)+1
        z.extractall(tmp)
        result=subprocess.run([sys.executable,"-B","-m","round4.review"],cwd=tmp,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        print(result.stdout.decode(errors="replace"))
        result.check_returncode()
    (R/"ROUND4_REVIEW.zip.sha256").write_text(sha(archive)+"  "+archive.name+"\n",encoding="ascii")
    print(len(d)+1,"entries",archive.stat().st_size,"bytes",sha(archive))
if __name__=="__main__": main()
