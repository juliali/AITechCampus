"""在用户有权使用的本地导出中检索，输出可复查的候选；无命中仅反映此文件。"""
import argparse,csv,json,sys,unicodedata
from pathlib import Path
def norm(x):return "".join(unicodedata.normalize("NFKC",x).casefold().split())
def query(f,terms):
    terms=[norm(x) for x in terms]
    if not all(terms):raise ValueError("空查询词")
    res=[];total=0
    with f.open(encoding="utf-8-sig",newline="") as s:
        r=csv.DictReader(s)
        if not {"编号","名称","别名或关键词","正文摘录","出处"}<=set(r.fieldnames or []):raise ValueError("索引字段不全")
        for row in r:
            total+=1
            if not row["出处"] or not row["编号"]:raise ValueError("缺少编号或出处")
            txt=norm(" ".join(row[k] for k in ("编号","名称","别名或关键词","正文摘录")))
            matched=[v for v in terms if v in txt]
            if matched:res.append({"匹配":matched,**row})
    return {"检索范围":str(f),"已读记录":total,"候选":res}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("index",type=Path);p.add_argument("terms",nargs="+");a=p.parse_args();sys.stdout.reconfigure(encoding="utf8")
    print(json.dumps(query(a.index,a.terms),ensure_ascii=False,indent=2))
