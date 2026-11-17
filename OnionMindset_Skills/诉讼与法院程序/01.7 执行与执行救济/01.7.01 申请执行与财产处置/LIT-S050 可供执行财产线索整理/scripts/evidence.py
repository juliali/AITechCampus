"""对本地材料建档：保留同内容的每个路径，记录哈希、页数、缺项及原件线索。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()
def inventory(folder,meta):
    if not folder.is_dir():raise ValueError("请提供案卷文件夹")
    notes={}
    if meta:
        with meta.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                key=r["相对路径"]
                if key in notes:raise ValueError("重复材料路径："+key)
                notes[key]=r
    rows=[];groups={};seen=set()
    for p in sorted(folder.rglob("*"),key=lambda f:f.as_posix()):
        if not p.is_file() or (meta and p.resolve()==meta.resolve()):continue
        if not p.resolve().is_relative_to(folder.resolve()):raise ValueError("材料链接指向输入目录之外："+str(p))
        rel=p.relative_to(folder).as_posix();seen.add(rel)
        fingerprint=digest(p);pages=None;status="非 PDF，页码由提交版本确认"
        if p.suffix.lower()==".pdf":
            try:
                from pypdf import PdfReader
                pdf=PdfReader(str(p));pages=len(pdf.pages);status="PDF原始页数"
            except Exception as e:status="页数待核："+type(e).__name__
        item=notes.get(rel,{})
        token=hashlib.sha256(rel.encode()).hexdigest()[:12]
        rows.append({"提交序号":len(rows)+1,"材料号":"E-"+token,"相对路径":rel,"SHA256":fingerprint,"字节":p.stat().st_size,"页数":pages,"页码说明":status,
        **{k:item.get(k) or "待补" for k in ("提交方","来源","证明目的","原件所在","主件号")}})
        groups.setdefault(fingerprint,[]).append(rel)
    if notes.keys()-seen:raise ValueError("元数据列有不存在的相对路径："+str(sorted(notes.keys()-seen)))
    return {"目录":rows,"同内容多路径":[v for v in groups.values() if len(v)>1],"口径":"材料号按相对路径稳定；同内容多份仍保留来源。修改文件后重新核指纹。"}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("--meta",type=Path)
    p.add_argument("--csv",type=Path,help="另存提交目录，须在输入树外且目标未存在")
    a=p.parse_args();sys.stdout.reconfigure(encoding="utf-8")
    if a.csv and (a.csv.resolve().is_relative_to(a.folder.resolve()) or a.csv.exists()):p.error("输出须为案卷外的新文件")
    result=inventory(a.folder,a.meta)
    if a.csv and result["目录"]:
        with a.csv.open("x",encoding="utf-8-sig",newline="") as dest:
            writer=csv.DictWriter(dest,fieldnames=list(result["目录"][0]));writer.writeheader()
            for item in result["目录"]:
                writer.writerow({k:("'"+v if isinstance(v,str) and v.startswith(("=","+","-","@","\t","\r")) else v) for k,v in item.items()})
    print(json.dumps(result,ensure_ascii=False,indent=2))
