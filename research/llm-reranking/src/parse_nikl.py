"""NIKL 비출판물 말뭉치(SJML) → 일기만 추린 parquet/CSV. 저자 실명은 버린다."""
import sys, glob, os, re
import xml.etree.ElementTree as ET
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
rows = []
for fp in glob.glob(os.path.join(src, "*.sjml")):
    raw = open(fp, encoding="utf-8-sig").read()
    raw = re.sub(r"&(?!(amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)", "&amp;", raw)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        print("skip", os.path.basename(fp), e); continue
    fi, si, tx = root.find("header/fileInfo"), root.find("header/sourceInfo"), root.find("text")
    a = si.find("author")
    paras = ["".join(p.itertext()).strip() for p in tx.iter("p")]
    rows.append(dict(
        file_id=fi.findtext("fileId"),
        category=fi.findtext("category").split(">")[-1].strip(),
        title=si.findtext("title"),
        author_id=a.get("id"), age=a.get("age"), occupation=a.get("occupation"), sex=a.get("sex"),
        handwriting=a.get("handwriting"),
        date=tx.get("date"), subclass=tx.get("subclass"),
        text="\n".join(p for p in paras if p),
    ))
df = pd.DataFrame(rows)
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["n_chars"] = df["text"].str.len()
print(df["category"].value_counts())
d = df[df["category"] == "일기"].copy()
print("diaries:", len(d), "authors:", d["author_id"].nunique())
print(d["occupation"].value_counts())
print(d["n_chars"].describe())
print(d["subclass"].str.replace("null_", "").value_counts().head(25))
d.to_csv(out, index=False, encoding="utf-8-sig")
