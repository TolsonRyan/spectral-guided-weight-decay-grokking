"""Portable, non-training, non-inference checks. Run from the root of the extracted archive."""
from .common import *
from . import audit,analysis,predict,final
import sys,zipfile,subprocess, tempfile
def review():
    if not __debug__: raise RuntimeError("Enable assertions")
    manifest=read(R/"MANIFEST.json")
    check(manifest)
    print("Payload SHA256 PASS",len(manifest),flush=True)
    subprocess.run([sys.executable,"-B","-m","round4.audit"],check=True)
    final.verify()
    checked=[]
    def compare(file,data):
        ref=rows(R/file)
        assert len(ref)==len(data)
        for a,b in zip(ref,data):
            assert a.keys()==b.keys()
            for k,v in b.items():
                if isinstance(v,(float,np.floating)):
                    if not np.isclose(float(a[k]),v,atol=1e-12,rtol=1e-12):
                        raise AssertionError((file,k,a[k],v))
                else: assert a[k]==("" if v is None else str(v)),(file,k,a[k],v)
        checked.append(file)
    analysis.write=predict.write=compare
    predict.evaluate()
    analysis.shrinkage(); analysis.mechanisms(); analysis.resources()
    print("Recomputed tables PASS",len(checked))
    subprocess.run([sys.executable,"-B","-m","unittest","test_model","round2.test_protocol",
        "round3.test_round3","round3.test_metrics","round4.test_round4"],check=True)
def package():
    assert audit.history()==read(R/"history.json")
    final.verify()
    files=[p for p in R.iterdir() if p.is_file() and p.name!="MANIFEST.json" and not p.name.startswith("ROUND4_REVIEW")]
    files.extend(Path(p) for p in ("model.py","train.py","evaluate.py","test_model.py","alignment.py",
        "PROVENANCE.md","requirements.txt","LITERATURE_REVIEW.md","ROUND1_METHODS.md","configs/round1.json",
        "round2/summary.csv","round2/diagnostics.json","round2/alignment.csv","round2/audit.csv",
        "round2/freeze.json","round2/ROUND2_METHODS.md","round3/ROUND3_METHODS.md","round3/ROUND3_RESULTS.md",
        "round3/historical.json","round3/development_lock.json","round3/confirmation_lock.json",
        "round3/REVIEW_MANIFEST.json","round3/CONFIRMATION_DESIGN.md"))
    for folder in (Path("round2"),H):
        files.extend(folder.glob("*.py"))
        files.extend((folder/"configs").glob("*.json"))
    files.extend(p for p in (H/"results").rglob("*") if p.is_file() and p.suffix in (".json",".csv"))
    for p,kind,_ in audit.all_runs():
        files.extend(p/x for x in ("config.json","environment.json","metrics.csv","spectra.npy","split.json","summary.json"))
        if kind in ("dev","confirm"): files.extend([p/"updates.npy",p/"step_000000.pt"])
        if kind=="confirm": files.append(p/"step_020000.pt")
    d=hashes(files)
    assert sum(p.endswith(".pt") for p in d)==62
    assert set(read(R/"FINAL_EVALUATION_LOCK.json")["sources"])<=d.keys()
    dump("MANIFEST.json",d)
    archive=R/"ROUND4_REVIEW.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in [*d,"round4/MANIFEST.json"]: z.write(p,p)
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=R) as tmp:
        assert z.testzip() is None and len(z.namelist())==len(d)+1
        z.extractall(tmp)
        subprocess.run([sys.executable,"-B","-m","round4.review"],cwd=tmp,check=True)
    (R/"ROUND4_REVIEW.zip.sha256").write_text(sha(archive)+"  "+archive.name+"\n",encoding="ascii")
    print(len(d)+1,"entries",archive.stat().st_size,"bytes",sha(archive))
if __name__=="__main__":
    if sys.argv[1:]==["package"]: package()
    else: review()
