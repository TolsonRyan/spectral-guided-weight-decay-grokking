"""Optional diagnostic only. Never writes or substitutes a checkpoint."""
from .audit import digest,load_state
from .common import *
import torch,os,subprocess,sys
from model import AdditionTransformer
def probe():
    seen=set()
    for stage in ("dev","confirm"):
        for p,r in runs(stage):
            c=read(p/"config.json"); seed=c["seed"]
            if seed in seen: continue
            seen.add(seed)
            sd=load_state(p,0)
            torch.manual_seed(seed)
            alt=AdditionTransformer(c).state_dict()
            print(json.dumps(dict(seed=seed,torch=torch.__version__,cpu=torch.backends.cpu.get_cpu_capability(),
                regenerated=digest(alt),saved=digest(sd),different=sum(int((sd[k]!=v).sum()) for k,v in alt.items()),
                max_abs=max(float((sd[k]-v).abs().max()) for k,v in alt.items()))))
if __name__=="__main__":
    if len(sys.argv)>1: probe()
    else:
        results=[]
        for mode in ("native","default","avx2"):
            env=os.environ.copy()
            if mode!="native": env["ATEN_CPU_CAPABILITY"]=mode
            out=subprocess.check_output([sys.executable,"-B","-m","round4.rng_probe","child"],env=env)
            results.extend(dict(request=mode,**json.loads(line)) for line in out.splitlines())
        write("rng_probe.csv",results)
