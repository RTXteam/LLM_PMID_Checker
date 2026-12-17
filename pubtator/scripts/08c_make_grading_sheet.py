"""Write the spreadsheet for blind human grading of 140 (edge, PMID) pairs.

The sheet holds no LLM verdicts. It shows what the LLM was shown in the main run: KG names, the
MeSH/Gene-enriched synonyms (first 10), the Biolink predicate definition, title and abstract.
Refuses to overwrite a sheet that already has grades in it.

Output: grading/blind_grading.xlsx
"""
import csv
import os
import re
import sys

import duckdb
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/grading/blind_grading.xlsx"
VERDICTS = ["yes", "maybe", "no"]
PROBLEMS = ["entity not in the text", "different concept or wrong gene/name", "both present, no relation stated",
            "related, but not in this way", "wrong sign or direction", "only hinted or hedged", "other"]
if os.path.exists(OUT) and any(r[0] for r in load_workbook(OUT)["Grade"].iter_rows(min_row=2, min_col=6, max_col=6, values_only=True)):
    sys.exit(f"{OUT} already contains grades; not overwriting it")

con = duckdb.connect()
nodes = f"read_json('{ROOT}/data/nodes.jsonl', format='newline_delimited', columns={{id:'VARCHAR', name:'VARCHAR'}})"
items = con.execute(f"""SELECT i.item, i.subject_curie, i.predicate, i.object_curie, i.PMID, a.title, a.abstract,
        s.name AS s_name, o.name AS o_name
    FROM '{ROOT}/data/samples/blind_items.parquet' i
    JOIN '{ROOT}/data/abstracts/abstracts.parquet' a ON substr(i.PMID, 6)::BIGINT = a.pmid
    JOIN {nodes} s ON s.id = subject_curie JOIN {nodes} o ON o.id = object_curie ORDER BY item""").df()
names = pd.read_csv(f"{ROOT}/data/names/curie_names_enriched.tsv", sep="\t", keep_default_na=False)
names = dict(zip(names.curie_id, names.all_names))
definition = {r["predicate"]: r["description"] for r in csv.DictReader(
    open(f"{os.environ.get('CHECKER_DIR', ROOT + '/LLM_PMID_Checker')}/data/biolink_data/biolink_predicates.tsv"), delimiter="\t")}

clean = lambda s: re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", s)
big = InlineFont(rFont="Arial", sz=11, b=True)
small = InlineFont(rFont="Arial", sz=9, color="00666666")
body = InlineFont(rFont="Arial", sz=10)
yellow = PatternFill("solid", fgColor="FFFF99")
header = PatternFill("solid", fgColor="D9E2EC")
line = Border(bottom=Side(style="thin", color="BBBBBB"))
wrap = Alignment(wrap_text=True, vertical="top")

wb = Workbook()
info = wb.active
info.title = "Instructions"
rules = [
    ("Blind grading of PubTator edges", True),
    ("Question for every row: does THIS title and abstract support THIS edge (subject - predicate - object)?", False),
    ("Fill in only the yellow columns of the sheet 'Grade'. 'Your verdict' is the one that counts; the reason and the notes are optional.", False),
    ("You can stop whenever you like. Every block of 7 rows has one edge of each predicate, so stopping after a full block (7, 14, 21 ... rows) keeps the sample balanced.", False),
    ("", False),
    ("The verdicts (the same rules the LLM was given)", True),
    ("yes = the relation is explicitly supported.", False),
    ("no = the relation is not mentioned, is contradicted, or is the opposite.", False),
    ("maybe = the evidence is indirect, ambiguous or only suggestive.", False),
    ("Judge the predicate by the definition shown in the row. A correlates with B does not support A causes B. A relation that only follows through a third entity does not count.", False),
    ("The subject and object may appear under another name or abbreviation. 'Also' lists some; use your own knowledge for the rest.", False),
    ("", False),
    ("If your verdict is not 'yes': main reason", True),
    ("entity not in the text = the subject or object is not discussed at all.", False),
    ("different concept or wrong gene/name = the text has something similar, but PubTator or the KG mapped it to the wrong concept.", False),
    ("both present, no relation stated = both are discussed, but nothing links them.", False),
    ("related, but not in this way = there is a relation, but not the one this predicate means.", False),
    ("wrong sign or direction = for example positive where the text says negative.", False),
    ("only hinted or hedged = suggested or speculated, not shown.", False),
    ("", False),
    ("Example of a filled-in row (made up)", True),
    ("Subject: aspirin | Predicate: causes | Object: headache | Text: 'Aspirin relieved headache in 60 percent of patients.'", False),
    ("Your verdict: no | Main reason: wrong sign or direction | Notes: treats, does not cause", False),
    ("", False),
    ("When done, save the file under the same name in the folder grading/ and run: python -I scripts/10_analyze.py", False),
]
info.column_dimensions["A"].width = 130
for i, (text, bold) in enumerate(rules, 1):
    c = info.cell(i, 1, text)
    c.font = Font(name="Arial", size=12 if bold else 11, bold=bold)
    c.alignment = wrap

ws = wb.create_sheet("Grade")
for j, (title, width) in enumerate([("#", 5), ("Subject", 26), ("Predicate", 31), ("Object", 26), ("Title and abstract", 105),
                                    ("Your verdict", 11), ("If not yes: main reason", 25), ("Notes", 26), ("PMID", 11)], 1):
    c = ws.cell(1, j, title)
    c.font, c.fill = Font(name="Arial", size=10, bold=True), header
    c.alignment = Alignment(wrap_text=True, vertical="center")
    ws.column_dimensions[c.column_letter].width = width


def entity(name, curie):
    also = [n for n in names.get(curie, "").split("|") if n.lower() != name.lower()][:10]
    return CellRichText(TextBlock(big, clean(name)), TextBlock(small, "\n\nAlso: " + clean("; ".join(also)) if also else " "))


for r in items.itertuples():
    k = r.item + 1
    text = clean(r.abstract)
    ws.cell(k, 1, r.item)
    ws.cell(k, 2).value = entity(r.s_name, r.subject_curie)
    ws.cell(k, 3).value = CellRichText(TextBlock(big, r.predicate[8:].replace("_", " ")), TextBlock(small, "\n\n" + definition[r.predicate]))
    ws.cell(k, 4).value = entity(r.o_name, r.object_curie)
    ws.cell(k, 5).value = CellRichText(TextBlock(InlineFont(rFont="Arial", sz=10, b=True), clean(r.title)), TextBlock(body, "\n\n" + text))
    link = ws.cell(k, 9, r.PMID[5:])
    link.hyperlink = f"https://pubmed.ncbi.nlm.nih.gov/{r.PMID[5:]}/"
    for j in range(1, 10):
        ws.cell(k, j).alignment, ws.cell(k, j).border = wrap, line
        if j in (1, 6, 7, 8, 9):
            ws.cell(k, j).font = Font(name="Arial", size=11 if j == 6 else 10, color="0563C1" if j == 9 else "000000")
        if j in (6, 7, 8):
            ws.cell(k, j).fill = yellow
    lines = 2 + len(r.title) / 100 + len(text) / 112 + 1          # rough number of wrapped lines
    side = 4 + len(definition[r.predicate]) / 33
    ws.row_dimensions[k].height = min(409, 13.2 * max(lines, side, 8))
last = len(items) + 1
for col, options in (("F", VERDICTS), ("G", PROBLEMS)):
    if col == "G":                         # these texts contain commas, so the list lives in a hidden sheet
        hidden = wb.create_sheet("lists")
        for i, o in enumerate(options, 1):
            hidden.cell(i, 1, o)
        hidden.sheet_state = "hidden"
        dv = DataValidation(type="list", formula1=f"=lists!$A$1:$A${len(options)}", allow_blank=True)
    else:
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
    dv.error, dv.showErrorMessage = "Please choose one of the listed options", True
    ws.add_data_validation(dv)
    dv.add(f"{col}2:{col}{last}")
ws.freeze_panes = "B2"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
wb.save(OUT)
long = int((items.abstract.str.len() + items.title.str.len() > 3200).sum())
print(f"wrote {OUT}: {len(items)} rows; {long} abstracts may be taller than Excel's maximum row height")
