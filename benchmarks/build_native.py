#!/usr/bin/env python3
"""Build LC native libraries in a NEW materialized workspace, never overwrite release binaries."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workdir',required=True)
    p.add_argument('--execute',action='store_true',help='Run hipcc in the pinned old DTK environment; no model started')
    a=p.parse_args();work=Path(a.workdir).resolve()
    subprocess.run([sys.executable,str(ROOT/'benchmarks/run.py'),'ssd_l3','--workdir',str(work),'--tag','lc-native-build'],check=True,stdout=subprocess.DEVNULL)
    cmd=['bash',str(work/'lc67_source/build.sh')]
    print(json.dumps({'command':cmd,'workspace':str(work),'release_binaries_unchanged':True,'gpu_validation':False},indent=2))
    if a.execute:
        subprocess.run(cmd,cwd=work,check=True)
        subprocess.run([sys.executable,str(work/'build_receipt.py'),'verify'],check=True)
if __name__=='__main__':main()
