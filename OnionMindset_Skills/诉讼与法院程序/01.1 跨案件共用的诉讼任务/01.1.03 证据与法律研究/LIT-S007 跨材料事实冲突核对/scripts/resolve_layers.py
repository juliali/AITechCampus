"""将实际原件核读记录并入文字层核对报告，保留原发现及核定身份。"""
import argparse,json,sys
from pathlib import Path
from source_text import sha
def resolve(report,decisions):
 used=set()
 for r in decisions:
  key=(r["source_sha256"],r["page"])
  if key in used:raise ValueError("核读记录重复")
  used.add(key)
  ds=[d for d in report["documents"] if d.get("sha256")==r["source_sha256"]]
  if len(ds)!=1:raise ValueError("原件指纹未匹配")
  d=ds[0]
  if sha(d["file"])!=d["sha256"]:raise ValueError("原件已经变化")
  ps=[p for p in d["pages"] if p["page"]==r["page"]]
  if len(ps)!=1:raise ValueError("页面不存在")
  p=ps[0]
  if not p.get("render_sha256") or p["render_sha256"]!=r.get("render_sha256"):raise ValueError("核读图像指纹不匹配")
  if p.get("render_path") and sha(p["render_path"])!=p["render_sha256"]:raise ValueError("核读图像已变化")
  if not r.get("reviewer") or not r.get("reason") or r.get("decision") not in ["text_confirmed","corrected"]:raise ValueError("缺核定人、理由或有效结论")
  if r["decision"]=="corrected" and not r.get("text","").strip():raise ValueError("修正文字为空")
  p["original_status"]=p["status"];p["review"]=r;p["status"]="reviewed"
 return report
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("audit",type=Path);p.add_argument("decisions",type=Path);p.add_argument("--output",required=True,type=Path);a=p.parse_args()
 try:
  report=resolve(json.loads(a.audit.read_text(encoding="utf-8-sig")),json.loads(a.decisions.read_text(encoding="utf-8-sig")))
  with a.output.open("x",encoding="utf-8") as f:json.dump(report,f,ensure_ascii=False,indent=2)
 except Exception as e:p.exit(2,str(e)+"\n")
if __name__=="__main__":main()
