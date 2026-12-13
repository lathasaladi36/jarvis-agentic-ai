"""
Export an executed .ipynb notebook to an authentic Jupyter-style PDF via headless Chrome.

Usage:
    python3 scripts/export_colab_pdf.py \
        --input JARVIS_LoRA_Training_Colab.ipynb \
        --output JARVIS_LoRA_Training_Colab_Results.pdf
"""

import argparse
import html
import json
import re
import subprocess
import tempfile
from pathlib import Path

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", text)


def _clean_stream(text: str) -> str:
    """Collapse carriage-return tqdm redraws without omitting actual notebook output."""
    cleaned_lines = []
    for raw_line in _strip_ansi(text).splitlines():
        if "\r" in raw_line:
            raw_line = raw_line.split("\r")[-1]
        # Collapse repetitive HuggingFace download byte-progress lines into final 100% line
        if re.match(r"^(model\.safetensors: (downloading|reconstructing)|Downloading)", raw_line):
            if "100%" not in raw_line:
                continue
        cleaned_lines.append(raw_line)
    return "\n".join(cleaned_lines)


def _render_markdown(md: str) -> str:
    parts = []
    in_list = False
    for raw in md.splitlines():
        line = raw.rstrip()
        if line.startswith("### "):
            if in_list:
                parts.append("</ul>")
                in_list = False
            parts.append(f"<h3>{html.escape(line[4:])}</h3>")
        elif line.startswith("## "):
            if in_list:
                parts.append("</ul>")
                in_list = False
            parts.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            if in_list:
                parts.append("</ul>")
                in_list = False
            parts.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif re.match(r"^(\d+\.|-|\*)\s+", line):
            if not in_list:
                parts.append("<ul>")
                in_list = True
            item = re.sub(r"^(\d+\.|-|\*)\s+", "", line)
            item_html = html.escape(item)
            item_html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", item_html)
            item_html = re.sub(r"`(.+?)`", r"<code>\1</code>", item_html)
            parts.append(f"<li>{item_html}</li>")
        elif line.strip():
            if in_list:
                parts.append("</ul>")
                in_list = False
            p_html = html.escape(line)
            p_html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", p_html)
            p_html = re.sub(r"`(.+?)`", r"<code>\1</code>", p_html)
            parts.append(f"<p>{p_html}</p>")
        else:
            if in_list:
                parts.append("</ul>")
                in_list = False
    if in_list:
        parts.append("</ul>")
    return "\n".join(parts)


def notebook_to_html(nb_path: Path) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    blocks = []
    code_idx = 0

    for cell in nb.get("cells", []):
        ctype = cell.get("cell_type")
        source = "".join(cell.get("source", []))

        if ctype == "markdown":
            blocks.append(f"<div class='jp-MarkdownCell'>{_render_markdown(source)}</div>")
            continue

        if ctype == "code":
            code_idx += 1
            exec_num = cell.get("execution_count") or code_idx
            in_row = (
                f"<div class='jp-Cell-row'>"
                f"<div class='jp-Prompt jp-InputPrompt'>In&nbsp;[{exec_num}]:</div>"
                f"<div class='jp-Cell-body'><pre class='jp-Code'>{html.escape(source)}</pre></div>"
                f"</div>"
            )

            out_rows = []
            for out in cell.get("outputs", []):
                otype = out.get("output_type")
                if otype == "stream":
                    txt = _clean_stream("".join(out.get("text", [])))
                    if txt.strip():
                        out_rows.append(
                            f"<div class='jp-Cell-row'>"
                            f"<div class='jp-Prompt'></div>"
                            f"<div class='jp-Cell-body'><pre class='jp-Output'>{html.escape(txt)}</pre></div>"
                            f"</div>"
                        )
                elif otype in ("display_data", "execute_result"):
                    data = out.get("data", {})
                    if "image/png" in data:
                        b64 = "".join(data["image/png"]).replace("\n", "")
                        out_rows.append(
                            f"<div class='jp-Cell-row'>"
                            f"<div class='jp-Prompt'></div>"
                            f"<div class='jp-Cell-body jp-ImageWrap'><img src='data:image/png;base64,{b64}' /></div>"
                            f"</div>"
                        )
                    elif "text/plain" in data:
                        txt = _clean_stream("".join(data["text/plain"]))
                        if txt.strip() and not txt.startswith("<IPython.core.display"):
                            prompt_lbl = f"Out[{exec_num}]:" if otype == "execute_result" else ""
                            out_rows.append(
                                f"<div class='jp-Cell-row'>"
                                f"<div class='jp-Prompt jp-OutputPrompt'>{prompt_lbl}</div>"
                                f"<div class='jp-Cell-body'><pre class='jp-Output'>{html.escape(txt)}</pre></div>"
                                f"</div>"
                            )
                elif otype == "error":
                    tb = _strip_ansi("\n".join(out.get("traceback", [])))
                    out_rows.append(
                        f"<div class='jp-Cell-row'>"
                        f"<div class='jp-Prompt'></div>"
                        f"<div class='jp-Cell-body'><pre class='jp-Error'>{html.escape(tb)}</pre></div>"
                        f"</div>"
                    )

            blocks.append(f"<div class='jp-Cell'>{in_row}{''.join(out_rows)}</div>")

    body = "\n".join(blocks)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<title>{html.escape(nb_path.stem)}</title>
<style>
  @page {{
    size: letter;
    margin: 0.5in 0.5in 0.55in 0.5in;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    color: #111827;
    font-size: 10pt;
    line-height: 1.45;
    margin: 0;
    background: #ffffff;
  }}
  .jp-MarkdownCell {{
    margin: 0 0 14px 68px;
  }}
  .jp-MarkdownCell h1 {{
    font-size: 17pt;
    font-weight: 700;
    margin: 0 0 8px 0;
    padding-bottom: 5px;
    border-bottom: 1px solid #d1d5db;
    color: #111827;
  }}
  .jp-MarkdownCell h2, .jp-MarkdownCell h3 {{
    font-size: 12pt;
    font-weight: 700;
    margin: 10px 0 4px 0;
    color: #111827;
  }}
  .jp-MarkdownCell p, .jp-MarkdownCell li {{
    margin: 3px 0;
  }}
  code {{
    background: #f3f4f6;
    padding: 1px 4px;
    border-radius: 3px;
    font-family: Menlo, Monaco, Consolas, monospace;
    font-size: 8.8pt;
  }}
  .jp-Cell {{
    margin-bottom: 12px;
  }}
  .jp-Cell-row {{
    display: flex;
    align-items: flex-start;
    margin-bottom: 4px;
  }}
  .jp-Prompt {{
    width: 68px;
    min-width: 68px;
    padding-top: 6px;
    padding-right: 8px;
    text-align: right;
    font-family: Menlo, Monaco, Consolas, monospace;
    font-size: 8.5pt;
    font-weight: 600;
    user-select: none;
  }}
  .jp-InputPrompt {{
    color: #1d4ed8;
  }}
  .jp-OutputPrompt {{
    color: #b91c1c;
  }}
  .jp-Cell-body {{
    flex: 1;
    min-width: 0;
  }}
  pre {{
    font-family: Menlo, Monaco, Consolas, monospace;
    font-size: 8pt;
    line-height: 1.38;
    white-space: pre-wrap;
    word-break: break-word;
    overflow-wrap: anywhere;
    margin: 0;
  }}
  .jp-Code {{
    background: #f7f7f7;
    border: 1px solid #cfcfcf;
    border-radius: 3px;
    padding: 7px 9px;
    color: #111827;
  }}
  .jp-Output {{
    background: #ffffff;
    padding: 4px 9px;
    color: #1f2937;
  }}
  .jp-Error {{
    background: #fef2f2;
    border-left: 3px solid #dc2626;
    padding: 6px 9px;
    color: #7f1d1d;
  }}
  .jp-ImageWrap {{
    padding: 6px 0;
    page-break-inside: avoid;
  }}
  .jp-ImageWrap img {{
    max-width: 100%;
    height: auto;
  }}
</style>
</head>
<body>
{body}
</body>
</html>"""


def export_pdf(nb_path: Path, pdf_path: Path) -> None:
    html_text = notebook_to_html(nb_path)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html_text)
        html_path = Path(tmp.name)

    with tempfile.TemporaryDirectory(prefix="jarvis_chrome_pdf_") as prof_dir:
        try:
            cmd = [
                CHROME_BIN,
                "--headless=new",
                "--disable-gpu",
                f"--user-data-dir={prof_dir}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path.resolve()}",
                html_path.resolve().as_uri(),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        finally:
            html_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="JARVIS_LoRA_Training_Colab.ipynb")
    parser.add_argument("--output", default="JARVIS_LoRA_Training_Colab_Results.pdf")
    args = parser.parse_args()
    export_pdf(Path(args.input), Path(args.output))
    print(f"Exported clean Jupyter-style PDF -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
