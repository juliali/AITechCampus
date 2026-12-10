
"""Compare every selected PDF's rendered OCR with its embedded text; neither is authoritative."""
import argparse,hashlib,json,re,subprocess,sys,tempfile,unicodedata,shutil
from collections import Counter
from pathlib import Path
VERSION="3.0.0"
NUM=re.compile(r"[+-]?(?:[A-Za-z]+\d+[A-Za-z0-9-]*|\d+(?:[-./:]\d+)*(?:%|‰)?)")
NEG=re.compile(r"并非|尚未|没有|不得|不能|不予|不是|无需|未曾|拒绝|禁止|不|未|无|非|否")
def normal(t):
    t=unicodedata.normalize("NFKC",t).replace("\r\n","\n")
    t=re.sub(r"(?<![A-Za-z0-9_])\d{1,3}(?:[, \u00a0\u202f]\d{3})+(?!\d)",lambda m:re.sub(r"[, \u00a0\u202f]","",m[0]),t)
    t=re.sub(r"(?<=\d)[ \t]*([./:])[ \t]*(?=\d)",r"\1",t)
    t=re.sub(r"(\d{4})[年/.-](\d{1,2})[月/.-](\d{1,2})日?",lambda m:f"{int(m[1]):04}-{int(m[2]):02}-{int(m[3]):02}",t)
    return t
def occurrences(t,rx):
    t=normal(t)
    return [{"value":m[0].casefold(),"line":t.count("\n",0,m.start())+1,"context":t[max(0,m.start()-20):m.end()+20]} for m in rx.finditer(t)]
def compare_text(a,b):
    if not b.strip():return {"status":"unreadable","findings":[{"type":"ocr_empty","severity":"high"}]}
    if not a.strip():return {"status":"ocr_only","findings":[{"type":"embedded_text_absent","severity":"info"}]}
    f=[]
    for kind,rx in [("numeric_difference",NUM),("negation_difference",NEG)]:
        left,right=occurrences(a,rx),occurrences(b,rx)
        x,y=Counter(r["value"] for r in left),Counter(r["value"] for r in right)
        if x!=y:f.append({"type":kind,"severity":"high","embedded_excess":dict(x-y),"ocr_excess":dict(y-x),"embedded_occurrences":left,"ocr_occurrences":right})
    def bag(t):return Counter(re.findall(r"[\u3400-\u9fff]|[a-z]+|\d+",normal(t).casefold()))
    x,y=bag(a),bag(b);den=sum(x.values())+sum(y.values())
    difference=1-2*sum((x&y).values())/den if den else 0
    if difference>=.20:f.append({"type":"text_difference","severity":"medium","ratio":round(difference,4)})
    # Detect reassignment of the same numeric values to different labelled clauses.
    def bindings(t):
        out={}
        for clause in re.split(r"[\n。；;]",normal(t)):
            anchor=re.sub(r"[\W\d_]+","",NUM.sub("",clause)).casefold()
            vals=tuple(m[0].casefold() for m in NUM.finditer(clause))
            if len(anchor)>=2 and vals:out.setdefault(anchor,[]).append(vals)
        return {k:Counter(v) for k,v in out.items()}
    x,y=bindings(a),bindings(b)
    changed=[k for k in x.keys()&y.keys() if x[k]!=y[k]]
    if changed:f.append({"type":"value_binding_difference","severity":"high","anchors":changed})
    def sequence(t):return re.findall(r"[\u3400-\u9fff]|[a-z]+|\d+(?:\.\d+)?",normal(t).casefold())
    if sequence(a)!=sequence(b):f.append({"type":"content_or_order_difference","severity":"medium","note":"文字或先后次序不同，须核原页关系；不自动认定实质冲突"})
    return {"status":"needs_review" if f else "aligned","findings":f,"text_difference_ratio":round(difference,4)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ocr(p,lang):
    if sys.platform=="win32":
        cmd=["powershell.exe","-NoProfile","-NonInteractive","-ExecutionPolicy","Bypass","-File",str(Path(__file__).with_name("ocr.ps1")),"-ImagePath",str(p),"-Language",lang]
    else:
        exe=shutil.which("tesseract")
        if not exe:raise RuntimeError("Tesseract unavailable")
        cmd=[exe,str(p),"stdout","-l",{"zh-Hans":"chi_sim","en-US":"eng"}.get(lang,lang)]
    r=subprocess.run(cmd,capture_output=True)
    if r.returncode:raise RuntimeError(r.stderr.decode("utf-8","replace")[-1500:])
    t=r.stdout.decode("utf-8-sig")
    lines=json.loads(t) if sys.platform=="win32" else t.splitlines()
    if not isinstance(lines,list) or any(not isinstance(x,str) for x in lines):raise ValueError("OCR must return string array")
    return lines
def parse_pages(s):
    ranges=[]
    for token in s.split(","):
        m=re.fullmatch(r"\s*([1-9]\d*)(?:-([1-9]\d*))?\s*",token)
        if not m or int(m[1])>int(m[2] or m[1]):raise argparse.ArgumentTypeError("Use 1,3-5 with positive ascending pages")
        ranges.append((int(m[1]),int(m[2] or m[1])))
    return ranges
def audit(files,selection=None,lang="zh-Hans",images_dir=None):
    from pypdf import PdfReader
    import pypdfium2 as pdfium
    report={"version":VERSION,"documents":[],"summary":{},"policy":"aligned only means no detected discrepancy; OCR is not truth; Arabic digits only; manual semantic review still required."}
    plans=[]
    for file in files:
        path=Path(file).resolve()
        if not path.is_file():raise ValueError("Missing PDF: "+str(path))
        d={"file":str(path),"sha256":sha(path),"total_pages":None,"selected_pages":[],"unselected_pages":[],"pages":[],"errors":[]}
        report["documents"].append(d)
        try:
            with pdfium.PdfDocument(str(path)) as pdf:n=len(pdf)
        except Exception as e:d["errors"].append(str(e));continue
        if not n:d["errors"].append("Empty PDF");continue
        if selection and any(end>n for start,end in selection):raise ValueError(f"{path.name}: selection outside 1..{n}")
        selected=sorted({p for a,z in selection for p in range(a,z+1)}) if selection else list(range(1,n+1))
        d.update(total_pages=n,selected_pages=selected,unselected_pages=sorted(set(range(1,n+1))-set(selected)))
        plans.append((path,d))
    for path,d in plans:
        try:reader=PdfReader(str(path));reader_error=None
        except Exception as e:reader=None;reader_error=str(e)
        try:pdf=pdfium.PdfDocument(str(path))
        except Exception as e:d["errors"].append(str(e));continue
        try:
            with tempfile.TemporaryDirectory(prefix="layer-audit-") as td:
                for number in d["selected_pages"]:
                    p={"page":number,"status":"unreadable","text_lines":[],"ocr_lines":[],"findings":[],"errors":[]}
                    d["pages"].append(p)
                    try:
                        if reader is None:raise ValueError(reader_error)
                        p["text_lines"]=(reader.pages[number-1].extract_text() or "").splitlines()
                    except Exception as e:p["errors"].append("text extraction: "+str(e))
                    page=bitmap=None
                    try:
                        page=pdf[number-1];w,h=page.get_size()
                        bitmap=page.render(scale=min(3,3000/max(w,h)))
                        img=Path(td)/f"{number}.png"
                        im=bitmap.to_pil().convert("RGB")
                        try:im.save(img)
                        finally:im.close()
                        p["render_sha256"]=sha(img)
                        if images_dir:
                            dest=Path(images_dir)/d["sha256"];dest.mkdir(parents=True,exist_ok=True)
                            keep=dest/f"{number}.png";shutil.copy2(img,keep);p["render_path"]=str(keep.resolve())
                        p["ocr_lines"]=ocr(img,lang)
                        p.update(compare_text("\n".join(p["text_lines"]),"\n".join(p["ocr_lines"])))
                        if p["errors"]:p["status"]="needs_review" if p["ocr_lines"] else "unreadable"
                    except Exception as e:p["errors"].append("render/OCR: "+str(e));p["status"]="unreadable"
                    finally:
                        if bitmap is not None:bitmap.close()
                        if page is not None:page.close()
        finally:pdf.close()
    counts=Counter(p["status"] for d in report["documents"] for p in d["pages"])
    report["summary"]={"documents":len(report["documents"]),"selected_pages":sum(len(d["selected_pages"]) for d in report["documents"]),"attempted_pages":sum(len(d["pages"]) for d in report["documents"]),"unselected_pages":sum(len(d["unselected_pages"]) for d in report["documents"]),"document_errors":sum(bool(d["errors"]) for d in report["documents"]),"status_counts":dict(counts)}
    return report
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images-dir",type=Path);p.add_argument("files",nargs="+",type=Path);p.add_argument("--pages",type=parse_pages);p.add_argument("--lang",default="zh-Hans");p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.output and a.output.resolve() in [f.resolve() for f in a.files]:p.error("Output must not overwrite source")
    if len(set(f.resolve() for f in a.files))!=len(a.files):p.error("Duplicate PDF")
    try:r=audit(a.files,a.pages,a.lang,a.images_dir)
    except (ValueError,OSError,ImportError) as e:p.exit(2,str(e)+"\n")
    payload=json.dumps(r,ensure_ascii=False,indent=2)
    if a.output:
        with a.output.open("x",encoding="utf-8") as f:f.write(payload+"\n")
    else:
        sys.stdout.reconfigure(encoding="utf-8");print(payload)
    return 1 if r["summary"]["document_errors"] or any(p["status"]!="aligned" for d in r["documents"] for p in d["pages"]) else 0
if __name__=="__main__":sys.exit(main())
