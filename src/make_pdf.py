# PDF-версия ноутбука без кода (на месте кода серая плашка) и личного файла пояснений.
# Ноутбук -> HTML (nbconvert, без ячеек кода) -> PDF через Chrome headless.
# Запуск: .venv/bin/python src/make_pdf.py  (результат в pdf/)
import copy, subprocess, tempfile
from pathlib import Path
import nbformat
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "pdf"
TMP = Path(tempfile.mkdtemp())
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
STUB = '<div class="code-stub">здесь вставка кода</div>'
CSS = """
<style>
@page { size: A4; margin: 12mm 10mm; }
body { font-size: 11.5pt; line-height: 1.45; }
.jp-Notebook, .jp-Cell, main { padding: 0 !important; margin: 0 !important; }
img { max-width: 100% !important; max-height: 90mm !important; width: auto !important; height: auto !important;
      object-fit: contain; break-inside: avoid; display: block; margin: 2px auto; }
table { font-size: 7.5pt !important; max-width: 100%; word-break: break-word; }
.jp-RenderedHTMLCommon td, .jp-RenderedHTMLCommon th { padding: 2px 4px !important; }
.jp-OutputArea-output, .jp-OutputArea-output pre { overflow: visible !important; white-space: pre-wrap !important; font-size: 8pt; }
.jp-RenderedMarkdown table { font-size: 9pt !important; }
.jp-RenderedMarkdown td:first-child, .jp-RenderedMarkdown th:first-child { min-width: 30mm; word-break: normal; hyphens: none; }
blockquote { border-left: 4px solid #eb6834; background: #fff5ee; padding: 4px 10px; margin: 8px 0; }
.code-stub { border-left: 4px solid #9aa0a6; background: #f1f3f4; color: #5f6368; font-style: italic;
             padding: 1px 8px; margin: 3px 0; font-size: 8pt; }
.jp-Cell { margin: 0 !important; padding: 2px 0 !important; }
.jp-OutputArea-child { margin: 0 !important; }
h1 { margin-top: 14px; } h2 { margin-top: 10px; }
h2, h3 { break-after: avoid; }
</style>
"""

def export(nb, name):
    ex = HTMLExporter(template_name="lab")
    ex.exclude_input = True
    ex.exclude_input_prompt = True
    ex.exclude_output_prompt = True
    html, _ = ex.from_notebook_node(nb)
    html = html.replace("</head>", CSS + "</head>")
    h = TMP / f"{name}.html"
    h.write_text(html, encoding="utf-8")
    pdf = OUT / f"{name}.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", h.as_uri()], check=True, capture_output=True)
    print(pdf, round(pdf.stat().st_size / 1e6, 1), "MB")

# 1) Ноутбук: перед каждой ячейкой кода пометка, служебные потоки stderr убираем
for nb_name in ["deepfake_detection"]:
    nb_path = ROOT / "notebooks" / f"{nb_name}.ipynb"
    if not nb_path.exists():
        continue
    nb = nbformat.read(nb_path, 4)
    cells = []
    for c in nb.cells:
        if c.cell_type == "code":
            cells.append(nbformat.v4.new_markdown_cell(STUB))
            c = copy.deepcopy(c)
            c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and o.get("name") == "stderr")]
        cells.append(c)
    nb.cells = cells
    export(nb, nb_name)

# 2) Markdown-файлы (личные пояснения, схема анализа): каждый в одну ячейку
for md_name in ["ПОЯСНЕНИЯ", "СХЕМА_АНАЛИЗА"]:
    md_path = ROOT / f"{md_name}.md"
    if md_path.exists():
        nb2 = nbformat.v4.new_notebook()
        nb2.cells = [nbformat.v4.new_markdown_cell(md_path.read_text(encoding="utf-8"))]
        export(nb2, md_name)
