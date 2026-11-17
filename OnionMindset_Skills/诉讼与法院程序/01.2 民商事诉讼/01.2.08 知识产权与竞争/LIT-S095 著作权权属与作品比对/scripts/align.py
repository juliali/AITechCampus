"""根据领域核对表，逐行对齐两份 CSV，保留单边项、差异及一对多歧义。"""
import argparse,csv,json,sys
from pathlib import Path
from collections import defaultdict
def read(f,keys,fields):
    rows=defaultdict(list)
    with f.open(encoding="utf-8-sig",newline="") as stream:
        reader=csv.DictReader(stream)
        if not set(keys+fields+["来源"])<=set(reader.fieldnames or []):raise ValueError("表头缺项："+str(keys+fields+["来源"]))
        for n,r in enumerate(reader,2):
            if None in r or any(r[k] is None for k in (*keys,*fields,"来源")):raise ValueError(f"第{n}行列数不符")
            key=tuple(r[k].strip() for k in keys)
            if not all(key) or not r["来源"].strip():raise ValueError(f"第{n}行缺业务键或原件位置")
            rows[key].append({"行":n,**r})
    return rows
def compare(a,b,sp):
    keys=sp["业务键"];fields=sp["对照栏"];left=read(a,keys,fields);right=read(b,keys,fields);out=[]
    for key in sorted(left.keys()|right.keys()):
        l=left.get(key,[]);r=right.get(key,[]);diff=[]
        if len(l)>1 or len(r)>1:status="多行待核"
        elif not l or not r:status="仅左表" if l else "仅右表"
        else:
            diff=[v for v in fields if l[0][v].strip()!=r[0][v].strip()]
            status="字段差异" if diff else "同值"
        out.append({"业务键":key,"状态":status,"差异字段":diff,"左侧":l,"右侧":r})
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("left",type=Path);p.add_argument("right",type=Path)
    a=p.parse_args();spec=json.loads(Path(__file__).with_name("对照口径.json").read_text("utf8"));sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(compare(a.left,a.right,spec),ensure_ascii=False,indent=2))
