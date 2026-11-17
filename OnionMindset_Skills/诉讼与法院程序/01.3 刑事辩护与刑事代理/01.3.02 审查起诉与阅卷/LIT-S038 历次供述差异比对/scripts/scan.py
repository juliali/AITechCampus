"""离线逐页识别。无文字层的 PDF 或图片走本机 OCR；原文摘录始终保留页行位置。"""
import argparse
import difflib
import hashlib
import json
import re
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

def normalize(text):
    return re.sub(r"\s+","",text).casefold()

def image_lines(path,lang):
    if os.name=="nt":
        exe=shutil.which("powershell.exe")
        if not exe:raise ValueError("缺 Windows PowerShell 或本机 OCR 语言包")
        cmd=[exe,"-NoProfile","-NonInteractive","-ExecutionPolicy","Bypass","-File",str(Path(__file__).with_name("ocr.ps1")),"-ImagePath",str(path.resolve()),"-Language",lang]
        r=subprocess.run(cmd,capture_output=True)
        if r.returncode:raise ValueError("Windows OCR 失败，请核对语言包、图像尺寸及权限："+r.stderr.decode("utf8","replace")[:280])
        return json.loads(r.stdout.decode("utf-8-sig"))
    exe=shutil.which("tesseract")
    if not exe:raise ValueError("缺 Tesseract 和 chi_sim 语言包")
    r=subprocess.run([exe,str(path),"stdout","-l","chi_sim" if lang.startswith("zh") else "eng"],capture_output=True)
    if r.returncode:raise ValueError(r.stderr.decode("utf8","replace"))
    return r.stdout.decode("utf8").splitlines()

def pages(path,lang,force):
    suffix=path.suffix.lower()
    if suffix==".pdf":
        from pypdf import PdfReader
        doc=PdfReader(str(path))
        for no,page in enumerate(doc.pages):
            text="" if force else page.extract_text() or ""
            if text.strip():
                yield no+1,"文字层",text.splitlines();continue
            import pypdfium2 as pdfium
            with tempfile.TemporaryDirectory() as t, pdfium.PdfDocument(str(path)) as source:
                pdfpage=source[no]
                try:
                    width,height=pdfpage.get_size()
                    bmp=pdfpage.render(scale=min(3,3000/max(width,height)))
                    try:
                        img=Path(t)/"page.png";bmp.to_pil().convert("RGB").save(img)
                        yield no+1,"OCR待核",image_lines(img,lang)
                    finally:bmp.close()
                finally:pdfpage.close()
    elif suffix in (".png",".jpeg",".jpg",".bmp"):
        yield 1,"OCR待核",image_lines(path,lang)
    elif suffix==".txt":
        for n,page in enumerate(path.read_text("utf-8-sig").split("\f"),1):
            yield n,"文本",page.splitlines()
    else:raise ValueError("请提供 PDF、PNG、JPG、BMP 或 UTF-8 TXT")
def extract(path,lang,force):
    pages_out=[]
    for n,mode,lines in pages(path,lang,force):
        rows=[{"行":i,"原文":line} for i,line in enumerate(lines,1) if line.strip()]
        pages_out.append({"页":n,"方式":mode,"状态":"可读" if rows else "未识别，须看原页","行":rows})
    return {"文件":str(path),"SHA256":hashlib.sha256(path.read_bytes()).hexdigest(),"页":pages_out}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("files",nargs="+",type=Path)
    p.add_argument("--topic",action="append",default=[],help="可重复；同一主题的字面检索词以 | 分隔")
    p.add_argument("--lang",default="zh-Hans");p.add_argument("--force-ocr",action="store_true")
    a=p.parse_args();docs=[extract(f,a.lang,a.force_ocr) for f in a.files];topics=[]
    for group in a.topic:
        keys=[normalize(k) for k in group.split("|") if k.strip()]
        if not keys:raise ValueError("空主题词")
        hits=[]
        for d in docs:
            loc=[]
            for page in d["页"]:
                for idx,line in enumerate(page["行"]):
                    if any(k in normalize(line["原文"]) for k in keys):
                        loc.append({"页":page["页"],**line,"上下文":page["行"][max(0,idx-1):idx+2]})
            hits.append({"文件":d["文件"],"命中":loc,"状态":"有定位" if loc else "未命中指定字词，须回原页查同义表达或漏识"})
        topics.append({"主题":group,"逐卷对照":hits})
    def flatten(d):
        return [(p["页"],l["行"],normalize(l["原文"])) for p in d["页"] for l in p["行"]]
    diffs=[]
    if len(docs)>=2:
        left=flatten(docs[0])
        for d in docs[1:]:
            right=flatten(d)
            matcher=difflib.SequenceMatcher(None,[v[2] for v in left],[v[2] for v in right],autojunk=False)
            diffs.append({"基准":docs[0]["文件"],"对照":d["文件"],"文字变化":[{"类型":op,"基准页行":[v[:2] for v in left[i:j]],"对照页行":[v[:2] for v in right[k:l]]} for op,i,j,k,l in matcher.get_opcodes() if op!="equal"]})
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({"逐卷":docs,"主题对照":topics,"文字差异索引":diffs,"复核":"回原件核人名、否定词和数字；未命中或文字变化不能直接推出供述矛盾。"},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
