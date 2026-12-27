import sys, os, re, subprocess, tempfile
import markdown

src = sys.argv[1]
out = sys.argv[2]

text = open(src, encoding="utf-8").read()

# Strip the manual TOC block ("## 目录" ... up to next "---") since the PDF gets
# its own table of contents; drop the markdown checkboxes/links style intact.
text = re.sub(r"^## 目录\n.*?\n---\n", "", text, count=1, flags=re.S | re.M)
# Strip markdown-only artifacts: checkbox markers and <br> tags left in table cells.
text = re.sub(r"^(\s*)- \[ \] ", r"\1- ", text, flags=re.M)
text = re.sub(r"<br\s*/?>", " ", text)
# Link cross-references to sibling .md notes (also inside <...> angle-bracket form).
text = re.sub(r"\[([^\]]+)\]\((?:<)?Day[^)]*(?:>)?\)", r"\1", text)
text = re.sub(r"\[([^\]]+)\]\((?:<)?\.\.[^)]*(?:>)?\)", r"\1", text)

md = markdown.Markdown(
    extensions=["tables", "fenced_code", "codehilite", "sane_lists", "toc", "nl2br"],
    extension_configs={
        "codehilite": {"css_class": "codehilite", "guess_lang": False},
        "toc": {"permalink": False, "toc_depth": "1-2"},
    },
)
html_body = md.convert(text)
toc_html = md.toc

css = """
@page { size: A4; margin: 16mm 14mm 16mm 14mm; }
* { box-sizing: border-box; }
body {
  font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
  font-size: 10.5pt; line-height: 1.65; color: #24292f;
  margin: 0;
}
h1 { font-size: 19pt; border-bottom: 2px solid #0969da; padding-bottom: 6px; margin: 26px 0 12px; color: #0969da; page-break-after: avoid; }
h2 { font-size: 14.5pt; border-bottom: 1px solid #d0d7de; padding-bottom: 4px; margin: 20px 0 10px; page-break-after: avoid; }
h3 { font-size: 12pt; margin: 16px 0 8px; page-break-after: avoid; }
p, li { orphans: 3; widows: 3; }
strong { color: #1f2328; }
code { font-family: Consolas, "Microsoft YaHei", monospace; font-size: 9pt; background: #f6f8fa; padding: 1px 4px; border-radius: 3px; }
pre { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 6px; padding: 9px 11px; overflow: hidden; white-space: pre-wrap; word-break: break-word; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 8.6pt; line-height: 1.5; }
blockquote { margin: 10px 0; padding: 6px 12px; border-left: 4px solid #0969da; background: #f0f6fc; color: #57606a; }
blockquote p { margin: 3px 0; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 9.5pt; page-break-inside: auto; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #d0d7de; padding: 5px 8px; text-align: left; vertical-align: top; }
th { background: #f6f8fa; font-weight: 600; }
hr { border: none; border-top: 1px solid #d0d7de; margin: 16px 0; }
a { color: #0969da; text-decoration: none; }
ul, ol { padding-left: 22px; }
.toc-page { page-break-after: always; }
.toc-page h1 { margin-top: 0; }
.toc-page ul { list-style: none; padding-left: 0; font-size: 10pt; }
.toc-page ul ul { padding-left: 18px; font-size: 9.3pt; color: #57606a; }
.toc-page li { margin: 2px 0; }
"""

html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>面试题汇总 Day 1-5</title>
<style>{css}</style></head>
<body>
<div class="toc-page"><h1>目录</h1>{toc_html}</div>
{html_body}
</body></html>
"""

with tempfile.TemporaryDirectory() as d:
    page = os.path.join(d, "page.html")
    with open(page, "w", encoding="utf-8") as f:
        f.write(html)
    chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    profile = os.path.join(d, "profile")
    args = [
        chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
        f"--user-data-dir={profile}", f"--print-to-pdf={os.path.abspath(out)}",
        "--no-sandbox", "--virtual-time-budget=5000", "file:///" + page.replace("\\", "/"),
    ]
    r = subprocess.run(args, capture_output=True, text=True, timeout=120)
    print("rc", r.returncode)
    if r.returncode != 0:
        print(r.stderr[-2000:])
print("written", out, os.path.getsize(out))
