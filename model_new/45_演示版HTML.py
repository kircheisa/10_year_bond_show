# -*- coding: utf-8 -*-
"""
演示版报告：把 时点预测曲线.html 换装成浅色高级研报风格(大标题、大字号、
滚动渐入、顶部进度条)，输出 时点预测演示_{asof}.html，并经 Chrome 无头导出同名 PDF。

用法: python 45_演示版HTML.py [源HTML路径]
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data_new" / "out"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

SKIN = """<style id="demo-skin">
/* ===== 演示主题(浅色高级研报风) ===== */
html { scroll-behavior:smooth }
body { background:#F7F6F2 !important; color:#2B3445 !important;
       font-size:15px !important }
h2 { font-size:27px !important; color:#1C2B4A !important;
     border-left:5px solid #B8860B !important; padding-left:14px !important;
     margin:0 0 18px !important }
h3 { color:#1C2B4A !important; font-size:17px !important }
body > div > h2:first-of-type { font-size:32px !important }
.card { background:#FFFFFF !important; border:1px solid #E4E0D5 !important;
        border-radius:14px !important; padding:26px 30px !important;
        margin-bottom:30px !important;
        box-shadow:0 2px 16px rgba(28,43,74,.08) !important }
.card b { color:#1C2B4A !important }
td,th { border-color:#E4E0D5 !important; color:#2B3445 !important;
        padding:10px 14px !important; font-size:14px !important }
th { background:#F0EBDD !important; color:#5A4A1F !important }
tr:nth-child(even) td { background:#FBFAF6 }
.note { color:#8A8574 !important }
p[style*="color:#888"] { color:#8A8574 !important }
table td b { font-size:15px }
/* 渐入动画 */
.sec-r { opacity:0; transform:translateY(28px);
         transition:opacity .9s cubic-bezier(.2,.7,.2,1),
                    transform .9s cubic-bezier(.2,.7,.2,1) }
.sec-r.show { opacity:1; transform:none }
/* 顶部进度条 */
#demoBar { position:fixed; top:0; left:0; height:3px; width:0;
           background:linear-gradient(90deg,#B8860B,#1C2B4A); z-index:99 }
/* 节标徽章 */
@media print {
  body { background:#fff !important }
  * { -webkit-print-color-adjust:exact !important;
      print-color-adjust:exact !important }
  .card, table { break-inside:avoid }
  .sec-r { opacity:1 !important; transform:none !important }
  @page { size:A4 portrait; margin:9mm }
}
</style>
<div id="demoBar"></div>
<script>
(function(){
  var cards = document.querySelectorAll('body > div');
  var io = new IntersectionObserver(function(es){
    es.forEach(function(e){ if (e.isIntersecting) e.target.classList.add('show'); });
  }, {threshold:0.08});
  cards.forEach(function(d, i){
    d.classList.add('sec-r');
    d.style.transitionDelay = Math.min(i * 60, 240) + 'ms';
    io.observe(d);
  });
  addEventListener('scroll', function(){
    var h = document.documentElement;
    var b = document.getElementById('demoBar');
    if (b) b.style.width = (h.scrollTop/(h.scrollHeight-h.clientHeight)*100)+'%';
  });
})();
</script>"""


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "时点预测曲线.html"
    html = src.read_text(encoding="utf-8")
    m = re.search(r"时点预测曲线 (\d{4}-\d{2}-\d{2})", html)
    asof = m.group(1) if m else "latest"

    body = re.search(r"<style>.*?</style>", html, re.S)
    html2 = html.replace("</head>", SKIN + "</head>", 1)
    out_html = OUT / f"时点预测演示_{asof}.html"
    out_html.write_text(html2, encoding="utf-8")
    print(f"演示版HTML: {out_html}")

    # ---- PDF（打印副本：展开折叠）----
    hp = html2
    hp = re.sub(r"<details(?![^>]*\bopen\b)([^>]*)>", r"<details open\1>", hp)
    print_css = ("<style>@page{size:A4 portrait;margin:9mm}"
                 "*{-webkit-print-color-adjust:exact!important;"
                 "print-color-adjust:exact!important}"
                 ".card{break-inside:avoid}"
                 ".sec-r{opacity:1!important;transform:none!important}"
                 "</style>")
    hp = hp.replace("</head>", print_css + "</head>", 1)
    browser = str(CHROME)
    with tempfile.TemporaryDirectory() as tmp:
        src2, dst = Path(tmp) / "d.html", Path(tmp) / "d.pdf"
        src2.write_text(hp, encoding="utf-8")
        subprocess.run([browser, "--headless", f"--user-data-dir={tmp}/p",
                        "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={dst}", src2.as_uri()],
                       timeout=180, capture_output=True)
        if not dst.exists() or dst.stat().st_size <= 1000:
            raise RuntimeError("演示版PDF导出失败")
        out_pdf = OUT / f"时点预测演示_{asof}.pdf"
        try:
            shutil.copyfile(dst, out_pdf)
        except PermissionError:
            out_pdf = OUT / f"时点预测演示_{asof}_更新版.pdf"
            shutil.copyfile(dst, out_pdf)
            print("[提示] 原PDF被占用(可能正在阅读器中打开)，已写入备用文件名；"
                  "关闭阅读器后重跑本脚本即可刷新原文件。")
    print(f"演示版PDF: {out_pdf}  ({out_pdf.stat().st_size//1024} KB)")


if __name__ == "__main__":
    main()
