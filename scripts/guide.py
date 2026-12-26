"""Render the offline handbook with: uv run --with mistune==3.4.0 python scripts/guide.py"""

import base64
import re
import tomllib
from pathlib import Path

import mistune

DOCS = Path(__file__).resolve().parents[1] / "docs"
STYLE = """
*{box-sizing:border-box}html{scroll-padding-top:24px}body{margin:0;background:#f8f9f6;color:#1b2824;font:17px/1.61 "Segoe UI",system-ui,sans-serif}
main{max-width:1220px;margin:auto;padding:0 40px;display:grid;grid-template-columns:244px minmax(0,1fr);gap:64px}
aside{position:sticky;top:0;padding:52px 0;height:100vh;overflow:auto}article{min-width:0;padding:48px 0 90px}
.brand,small,button,pre,code{font-family:Consolas,"Courier New",monospace}.brand{font-weight:bold;font-size:23px;letter-spacing:-.04em;color:#133a30}
.brand span{color:#087854}small{display:block;color:#54685f;font-size:12px;letter-spacing:.08em;margin:28px 0 12px}
a{color:#006849;text-underline-offset:3px;overflow-wrap:anywhere}nav a{display:flex;gap:12px;align-items:baseline;color:#35433e;font-weight:500;line-height:1.35;font-size:15px;text-decoration:none;padding:9px 10px;border-left:2px solid #d5ded8}
nav a span{flex:none;white-space:nowrap;color:#64736c;font:13px Consolas,monospace}nav a:hover,nav a.active{background:#e2f2e9;border-color:#087854;color:#005638}
h1,h2,h3{letter-spacing:-.025em;line-height:1.2;text-wrap:balance}h1{font-size:clamp(34px,4vw,47px);max-width:740px;margin:6px 0 18px}
h1+p{font-size:20px;line-height:1.55;color:#42534a;max-width:740px}
h2{font-size:30px;margin:52px 0 18px;padding-top:24px;border-top:1px solid #b9cac2}
h2:before{content:attr(data-num);color:#00805b;font:18px Consolas,monospace;margin-right:14px}
h3{font-size:22px;margin:30px 0 14px}p{margin:14px 0}li{margin:9px 0}ol,ul{padding-left:25px}li::marker{font-weight:bold;color:#087854}
img{display:block;width:100%;height:auto;border-radius:8px}article>p:first-of-type+ p{font-size:15px}
.box{max-width:100%;overflow-x:auto;border:1px solid #cedbd3;border-radius:8px;background:white;margin:20px 0}
table{font-size:15px;line-height:1.48;border-spacing:0;border-collapse:collapse;width:100%}td,th{padding:12px 14px;min-width:103px;text-align:left;vertical-align:top}
th{background:#e1eee7;color:#144d3d}td{border-top:1px solid #e0e8e1}td:first-child{font-weight:600;min-width:142px}
code{font-size:.94em;overflow-wrap:anywhere;background:#e6eee8;padding:1px 4px;color:#114b3a;border-radius:4px}pre{margin:0;background:#142522;color:#e4faea;overflow:auto;padding:15px 20px;font-size:15px;line-height:1.55}pre code{font:inherit;background:none;color:inherit;padding:0}
.command{margin:18px 0;border-radius:8px;overflow:hidden}.bar{display:flex;justify-content:space-between;align-items:center;padding:8px 18px;background:#233936;color:#9be2bf;font:14px Consolas,monospace}
button{color:#fff;border:1px solid #718c82;padding:6px 10px;background:transparent;border-radius:5px;cursor:pointer}button:hover{background:#376154}
.print{color:#155d44;margin-top:24px}.print:hover{background:#e2f2e9}.home{display:none}
@media(max-width:930px){main{display:block;max-width:850px;padding:0 22px}aside{height:auto;position:static;padding:24px 0 0}nav{display:grid;grid-template-columns:1fr 1fr}.print{display:none}article{padding:24px 0}h2{font-size:26px;margin-top:38px}.home{display:block;position:fixed;right:12px;bottom:14px;background:#164a3e;color:white;font-size:20px;border-radius:30px;text-decoration:none;padding:3px 14px}}
@media(max-width:550px){body{font-size:16px}main{padding:0 16px}nav{display:block}nav a{padding:6px 8px}h1+p{font-size:18px}pre{font-size:14px}td,th{padding:9px}td:first-child{min-width:110px}}
@media screen and (max-width:620px){
.box table.stacked,.stacked tbody,.stacked tr,.stacked td{display:block;width:100%}
.stacked thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
.stacked td{display:grid;grid-template-columns:33% 1fr;gap:12px;padding:10px 12px;overflow-wrap:anywhere;border:none}
.stacked td:first-child{background:#e2eee7;font-weight:600}
.stacked td::before{content:attr(data-heading);color:#34584b;font-size:13px;font-weight:600}
.stacked tr+tr{border-top:1px solid #bfd2c8}
.stacked td code{justify-self:start;align-self:start;max-width:100%}
pre{white-space:pre-wrap;overflow-wrap:anywhere}
}
@media print{body{background:white;font-size:10pt}main{display:block;padding:0}article{padding:0}aside,.bar,.home{display:none}h1{font-size:24pt}h2{font-size:18pt;margin-top:20px}h1,h2,h3{break-after:avoid}pre,td,th,table{font-size:9pt}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:black;background:white;border:1px solid #aaa}td,th,td:first-child{min-width:0}img{max-width:75%;margin:auto}tr,pre,img{break-inside:avoid}.box{overflow:visible}code{color:black}a{color:inherit}}
"""
JS = """
document.querySelectorAll('table').forEach(table=>{
 const cols=Array.from(table.querySelectorAll('th'),cell=>cell.textContent);
 if(cols.length<=2)return;
 table.querySelectorAll('tbody tr').forEach(row=>Array.from(row.cells).forEach((cell,i)=>{
  cell.dataset.heading=cols[i];
  const value=document.createElement('span');
  value.append(...cell.childNodes);cell.append(value);
 }));
 table.classList.add('stacked');
});
const headings=Array.from(document.querySelectorAll('h2'));
const links=Array.from(document.querySelectorAll('nav a'));
function mark(){
 let active=0;
 headings.forEach((h,i)=>{if(h.getBoundingClientRect().top<=65)active=i});
 links.forEach((link,i)=>link.classList.toggle('active',i===active));
}
window.addEventListener('scroll',mark,{passive:true});mark();
document.querySelector('.print').onclick=()=>window.print();
document.querySelectorAll('.command button').forEach(button=>{
 button.onclick=async()=>{
  const code=button.closest('.command').querySelector('code');
  try{await navigator.clipboard.writeText(code.textContent.trimEnd());button.textContent='Скопировано'}
  catch{
   const range=document.createRange();range.selectNodeContents(code);
   const selection=window.getSelection();selection.removeAllRanges();selection.addRange(range);
   button.textContent='Нажмите Ctrl+C';
  }
  setTimeout(()=>button.textContent='Копировать',2400);
 };
});
"""


def render():
    project = (DOCS.parent / "pyproject.toml").read_text(encoding="utf-8")
    version = tomllib.loads(project)["project"]["version"]
    markdown = mistune.create_markdown(escape=True, plugins=["table"])
    body = markdown((DOCS / "guide.md").read_text(encoding="utf-8"))
    sections = []

    def section(match):
        i = len(sections) + 1
        title = match[1]
        sections.append(f'<a href="#s{i}"><span>{i:02}</span>{title}</a>')
        return f'<h2 id="s{i}" data-num="{i:02}">{title}</h2>'

    body = re.sub(r"<h2>(.*?)</h2>", section, body)
    body = body.replace("<table>", '<div class="box"><table>').replace("</table>", "</table></div>")
    body = body.replace(
        "<pre>", '<div class="command"><div class="bar">PowerShell<button>Копировать</button></div><pre>'
    ).replace("</pre>", "</pre></div>")
    shot = "media/guide-search.png"
    image = base64.b64encode((DOCS / shot).read_bytes()).decode("ascii")
    body = body.replace(f'src="{shot}"', f'src="data:image/png;base64,{image}"')
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TechRAG · Руководство пользователя</title><style>{STYLE}</style></head>
<body id="top"><main><aside><div class="brand"><span>&gt;</span> TechRAG</div><small>РУКОВОДСТВО / {version}</small>
<nav aria-label="Оглавление">{"".join(sections)}</nav>
<button class="print">Печать / PDF</button></aside><article>{body}</article></main>
<a class="home" href="#top" aria-label="К оглавлению">↑</a><script>{JS}</script></body></html>"""


if __name__ == "__main__":
    (DOCS / "guide.html").write_text(render(), encoding="utf-8", newline="\n")
