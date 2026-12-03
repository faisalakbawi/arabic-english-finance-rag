"""Collect finance / economics / crypto Wikipedia articles (English only in the published run: the Arabic Wikipedia search index was still "loading" on the datasets-server for the whole session) from the Hugging Face
`wikimedia/wikipedia` dataset (20231101 snapshot) using the datasets-server full-text search API.
Wikipedia text is CC BY-SA 4.0; every record keeps its title and URL so answers can cite the page."""
import json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

QUERIES = {
 "en": ["bitcoin", "ethereum cryptocurrency", "blockchain technology", "stablecoin", "central bank monetary policy", "inflation rate",
        "interest rates", "stock market", "stock exchange", "bond market yield", "foreign exchange market", "gross domestic product",
        "recession economic growth", "unemployment rate", "international trade tariffs", "commercial bank", "financial crisis",
        "oil prices OPEC", "gold standard", "currency exchange rate", "federal reserve", "sovereign debt", "venture capital",
        "hedge fund", "mutual fund index", "derivatives futures options", "taxation income tax", "public finance budget deficit",
        "economic indicators", "supply and demand", "Islamic banking finance", "mining proof of work", "initial public offering",
        "insurance", "real estate market", "financial regulation", "money supply", "international monetary fund", "world bank", "economy of Iraq"],
 "ar": ["بيتكوين", "عملة مشفرة", "بلوكتشين", "البنك المركزي", "السياسة النقدية", "التضخم", "سعر الفائدة", "سوق الأسهم", "بورصة",
        "سوق السندات", "سوق العملات", "الناتج المحلي الإجمالي", "ركود اقتصادي", "البطالة", "التجارة الدولية", "مصرف تجاري",
        "أزمة مالية", "النفط أوبك", "معيار الذهب", "سعر الصرف", "الاحتياطي الفيدرالي", "الدين العام", "رأس المال الجريء", "صندوق استثمار",
        "المشتقات المالية", "ضريبة الدخل", "الميزانية العامة العجز", "مؤشرات اقتصادية", "العرض والطلب", "المصرفية الإسلامية",
        "الاكتتاب العام", "التأمين", "سوق العقارات", "التنظيم المالي", "عرض النقود", "صندوق النقد الدولي", "البنك الدولي", "اقتصاد العراق",
        "اقتصاد السعودية", "اقتصاد مصر"],
}
CFG = {"en": "20231101.en", "ar": "20231101.ar"}

def search(args):
    lang, q = args
    rows = []
    for off in (0, 100):
        url = ("https://datasets-server.huggingface.co/search?" + urllib.parse.urlencode(
            {"dataset": "wikimedia/wikipedia", "config": CFG[lang], "split": "train", "query": q, "offset": off, "length": 100}))
        for attempt in range(4):
            try:
                d = json.load(urllib.request.urlopen(url, timeout=90))
                rows += [r["row"] for r in d.get("rows", [])]
                break
            except Exception as e:
                time.sleep(3 * (attempt + 1))
    print(lang, q, len(rows), flush=True)
    return lang, rows

def main():
    jobs = [(l, q) for l in QUERIES for q in QUERIES[l]]
    seen, out = set(), open("data/wikipedia.jsonl", "w", encoding="utf-8")
    counts = {"en": 0, "ar": 0}
    with ThreadPoolExecutor(3) as ex:
        for lang, rows in ex.map(search, jobs):
            for r in rows:
                key = (lang, r["title"])
                if key in seen or len(r["text"]) < 1500: continue
                seen.add(key); counts[lang] += 1
                out.write(json.dumps({"lang": lang, "title": r["title"], "url": r["url"], "source": "wikipedia",
                                      "text": r["text"]}, ensure_ascii=False) + "\n"); out.flush()
    print("done", counts, flush=True)

if __name__ == "__main__":
    main()
