"""以已经核对的请求、事实和引证导出可编辑 Word 工作稿，并保留未决事项。"""
import argparse,json
from pathlib import Path
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn
def render(case,dest):
    if dest.suffix.lower()!=".docx":raise ValueError("输出须为 docx")
    if dest.exists():raise FileExistsError("输出已存在；请另起文件名")
    title=case["标题"].strip();sections=case["段落"];sources=case["材料"]
    if not title or not sections:raise ValueError("缺标题或段落")
    doc=Document();style=doc.styles["Normal"];style.font.name="宋体";style._element.rPr.rFonts.set(qn("w:eastAsia"),"宋体");style.font.size=Pt(12)
    doc.add_heading(title,0);doc.add_paragraph("律师审阅稿")
    for section in sections:
        doc.add_heading(section["栏目"],1)
        for r in section["内容"]:
            if not r["文字"].strip():raise ValueError("存在空正文")
            ids=r["依据"]
            if any(i not in sources for i in ids):raise ValueError("引用了不存在的材料")
            doc.add_paragraph(r["文字"]+("〔"+"、".join(ids)+"〕" if ids else ""))
    doc.add_heading("材料索引",1)
    for k,v in sources.items():doc.add_paragraph(k+"　"+v)
    if case.get("待确认"):
        doc.add_heading("待确认事项",1)
        for s in case["待确认"]:doc.add_paragraph(s)
    doc.save(dest)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("input",type=Path);p.add_argument("output",type=Path);a=p.parse_args();render(json.loads(a.input.read_text("utf-8-sig")),a.output)
