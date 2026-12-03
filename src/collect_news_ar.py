"""Sample Arabic economy and technology news articles from the open Arabic multidomain news corpus (Hugging Face,
Mohamed-almansop/Arabic-Multidomain-News-Dataset, MIT per its card). The corpus has no titles or URLs, so the
first sentence is used as the document title and the source is cited as the corpus."""
import csv, json, random, re, sys, os, urllib.request
RAW = "data/news_ar_raw.csv"
URL = "https://huggingface.co/datasets/Mohamed-almansop/Arabic-Multidomain-News-Dataset/resolve/main/multisource_news_dataset_arabic.csv"
KEEP = {"اقتصاد": 1800, "ريادة أعمال": 600}
if not os.path.exists(RAW):
    urllib.request.urlretrieve(URL, RAW)
csv.field_size_limit(10**9)
random.seed(7)
pool = {k: [] for k in KEEP}
with open(RAW, encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        c = row["category"]
        if c in pool and 600 <= len(row["text"]) <= 6000:
            pool[c].append(row["text"].strip())
with open("data/news_ar.jsonl", "w", encoding="utf-8") as out:
    n = 0
    for c, k in KEEP.items():
        seen = set()
        random.shuffle(pool[c])
        for t in pool[c]:
            key = t[:80]
            if key in seen: continue
            seen.add(key)
            title = re.split(r"[.؟!\n]", t, 1)[0][:120]
            out.write(json.dumps({"lang": "ar", "title": title, "url": None, "source": "arabic-news-corpus", "text": t}, ensure_ascii=False) + "\n")
            n += 1
            if len(seen) >= k: break
print("news docs", n)
