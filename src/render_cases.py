"""Export one standalone, script-free HTML comparison per selected query."""
import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq

from .utils.files import load


FEATURED = {
    (128, "21"): ("排名下降", "能源和农产品市场最近有哪些趋势？",
                  "正页原来最匹配的图块还在绿色簇内，但合并后匹配分下降得更多。"),
    (128, "22"): ("排名改善", "中东和北非的经济形势怎样影响国际油价？",
                  "两页的匹配分都下降了，竞争页降得更多，正页反而进入前五。"),
    (64, "6"): ("匹配位置变化", "小型国家通常面临哪些财政挑战？",
                "正页的橙框落在绿色簇外。压缩后，匹配最强的簇没有包含原最佳图块。"),
}
KINDS = {"harmful": "受损", "beneficial": "改善", "stable": "稳定"}


def key(c):
    return c["k"], c["qid"]


def filename(pair):
    return "index.html" if pair == (128, "21") else f"ward-{pair[0]}-query-{pair[1]}.html"


def menu(case, cases):
    def link(pair, text):
        active = ' aria-current="page"' if pair == key(case) else ""
        return f'<a href="{filename(pair)}"{active}>{text}</a>'

    featured = "".join(link(pair, f"查询 {pair[1]}　{title} · {pair[0]} 个向量")
                       for pair, (title, _, _) in FEATURED.items())
    rows = []
    for k in (128, 64, 34):
        links = [link(key(c), f'查询 {c["qid"]} · {KINDS[c["kind"]]}')
                 for c in cases if c["k"] == k]
        rows.append(f'<div class="other">每页 {k}　{" ".join(links)}</div>')
    return ('<header><h1>Economics　页面匹配复查</h1>'
            '<span class="muted">完整表示 1,024 个向量 → Ward 压缩</span></header>'
            f'<nav>{featured}</nav><details><summary>展开全部 {len(cases)} 个案例</summary>'
            f'{"".join(rows)}</details>')


def token(c, j):
    return escape(c["tokens"][j].replace("▁", "").replace("\n", "↵") or "空格")


def state(c):
    inputs, css, body, extra, readout = [], [], [], [], []
    for j in range(len(c["tokens"])):
        checked = " checked" if j == c["primary"] else ""
        inputs.append(f'<input type="radio" class="radio" name="pick" id="t{j}"{checked}>')
        target = f"#t{j}:checked ~ "
        css.append(f'{target}#guide .s{j}{{display:block}}'
                   f'{target}#guide .chips label[for=t{j}]{{background:#104673;color:white}}'
                   f'#t{j}:focus-visible ~ #guide label[for=t{j}]{{outline:3px solid #d85800}}')
        dest = body if j in c["body"] else extra
        dest.append(f'<label for="t{j}" title="词元 {j+1}">{token(c,j)}</label>')
        change = c["contribution"][j]
        impact = "正页优势增加" if change > 0 else "正页优势减少" if change < 0 else "分差不变"
        readout.append(f'<div class="slice s{j}">已选 <strong>{token(c,j)}</strong>（第 {j+1} 个词元）'
                       f'　这个词元使{impact} {abs(change):.4f}。切换词元只改变下方标记，整页排名固定。</div>')
    controls = (f'<div class="chips">点词看图块　{"".join(body)}</div>'
                f'<div class="controls"><label for="t{c["primary"]}">回到主导词元</label>'
                f'<label for="t{c["body_primary"]}">正文主导词元</label></div>'
                f'<details><summary>提示和扩展词元</summary><div class="chips">{"".join(extra)}</div></details>'
                f'<div class="selected">{"".join(readout)}</div>')
    return "".join(inputs), "".join(css), controls


def overlay(p, j):
    a = p["full_matches"][j]
    members = [k for k, label in enumerate(p["labels"]) if label == p["ward_matches"][j]]
    def rect(i, style):
        return f'<rect x="{i%32}" y="{i//32}" width="1" height="1" class="{style}"/>'
    graphic = ('<svg viewBox="0 0 32 32" preserveAspectRatio="none" aria-hidden="true">'
               + "".join(rect(i, "cluster") for i in members) + rect(a, "full") + "</svg>")
    old, new = p["full_peaks"][j], p["ward_peaks"][j]
    status = "仍在" if a in members else "不在"
    ties = f'　并列数 {p["full_ties"][j]} → {p["ward_ties"][j]}'
    description = (f'<div class="metric">最高匹配分　{old:.3f} → {new:.3f}　变化 {new-old:+.3f}</div>'
                   f'<small>第 {a//32+1} 行、第 {a%32+1} 列，原图块{status}最佳簇中'
                   f'（{len(members)} 个图块）{ties}</small>')
    return a, description, graphic


def sheet(c, p, image, heading):
    descriptions, graphics, css = [], [], []
    image_id = f'page{p["page"]}'
    for j in range(len(c["tokens"])):
        a, description, graphic = overlay(p, j)
        descriptions.append(f'<div class="slice s{j}">{description}</div>')
        graphics.append(f'<div class="slice s{j}">{graphic}</div>')
        x = min(100-50/2.35, max(50/2.35, (a%32+.5)*100/32))
        y = (a//32+.5)*100/32
        css.append(f'#t{j}:checked ~ #guide #{image_id} .zoom .plane'
                   f'{{left:50%;transform:translate(-{x:.5f}%,-{y:.5f}%)}}')
    plane = (f'<div class="plane"><img src="{image}" alt="页面 {p["page"]}">'
             f'{"".join(graphics)}</div>')
    return (f'<article id="{image_id}"><div class="bar"><h3>{heading} {p["page"]}</h3>'
            f'<h3>第 {p["full_rank"]} 名 → 第 {p["ward_rank"]} 名</h3></div>'
            f'{"".join(descriptions)}<div class="zoomblock"><p class="caption">原最佳图块附近放大</p>'
            f'<div class="frame zoom">{plane}</div></div><p class="caption">原页与全部匹配位置</p>'
            f'<div class="frame entire">{plane}</div></article>', "".join(css))


def build(case, cases, pages, template):
    radios, css, controls = state(case)
    content = []
    for p, name in zip(case["pages"], ("标注相关页", "未标正竞争页")):
        article, rules = sheet(case, p, pages[p["page"]], name)
        content.append(article)
        css += rules
    k, q = key(case)
    _, title, detail = FEATURED.get((k, q), ("", "", ""))
    question = escape(case["query"])
    subtitle = f'<p class="muted">{question}</p>' if title else ""
    comment = f'默认看 {token(case, case["primary"])}。{detail}' if detail else ""
    html = f"""{menu(case, cases)}
{radios}
<div id="guide">
<section>
<h2>查询 {q} · Ward {k}　{title or question}</h2>{subtitle}
<p class="result">{comment}</p>
<p>正页总分减竞争页总分　{case["full_margin"]:+.3f} → {case["ward_margin"]:+.3f}　
<span class="muted">正数表示正页领先，负数表示竞争页领先。　nDCG@5 变化 {case["delta"]:+.4f}</span></p>
{controls}
</section>
<div class="legend"><b>橙框</b> 原最佳图块　<strong>绿色</strong> Ward 最佳簇成员　
<label><input id="hide" type="checkbox">隐藏标记</label>
<label><input id="compact" type="checkbox">隐藏放大图</label>
<label><input id="wide" type="checkbox">单列大图</label></div>
<main>{"".join(content)}</main>
<footer>坐标从 1 开始，并列展示首个。绿色标出形成最佳代表的全部原图块。暖色与绿色只反映模型响应，不代表人工证据标注。
未标正页可能也包含相关信息。每个词元的分差变化相加得到两页总分差的变化。数值按未舍入得分计算。</footer>
</div>"""
    return template.replace("/*STATE*/", css).replace("<!--CONTENT-->", html)


def render(output):
    cases = load("runs/capacity-analysis/examples.json")
    needed = {p["page"] for case in cases for p in case["pages"]}
    data = Path(load("configs/verification.json")["economics"])
    corpus, = (data / "corpus").glob("*.parquet")
    pages = {}
    for batch in pq.ParquetFile(corpus).iter_batches(batch_size=8, columns=["corpus-id", "image"]):
        for item in batch.to_pylist():
            pid = item["corpus-id"]
            if pid in needed:
                raw = item["image"]["bytes"]
                with Image.open(BytesIO(raw)) as im:
                    mime = Image.MIME[im.format]
                    im.verify()
                pages[pid] = f"data:{mime};base64," + base64.b64encode(raw).decode()
    files = {filename(key(c)) for c in cases}
    if pages.keys() != needed or len(files) != len(cases) or not FEATURED.keys() <= {key(c) for c in cases}:
        raise ValueError("Missing pages, duplicate cases or incomplete selection")
    template = Path(__file__).with_name("case_viewer.html").read_text(encoding="utf-8")
    template = template.split("<!--SOURCE-->")[0] + "</body></html>"
    output.mkdir(parents=True, exist_ok=False)
    for c in cases:
        (output / filename(key(c))).write_text(build(c, cases, pages, template), encoding="utf-8")
    print(f"Exported {len(cases)} comparisons from {len(pages)} pages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)

