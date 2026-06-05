import json
import math
import re
import time
from nltk.stem import PorterStemmer
from urllib.parse import urlparse
 
# --- Load index files ---
print("Loading index...")
with open("lexicon.json", "r") as f:
    lexicon = json.load(f)
 
with open("doc_id_map.json", "r") as f:
    doc_id_map = json.load(f)
 
total_docs = len(doc_id_map)
stemmer = PorterStemmer()
print(f"Index loaded. {total_docs} documents indexed.\n")
 
def tokenize_and_stem(query):
    words = re.findall(r"[a-zA-Z0-9]+", query.lower())
    return [stemmer.stem(w) for w in words]

# --------- Disk-Based Lookup ---------:
# Instead of loading entire index -> Use lexicon file to
# jump (seek) directly to the specific byte offset of the term
def get_postings_list(term, index_file):
    # seeks to term's byte offset in the index file and returns its postings list
    if term not in lexicon:
        return None
    offset = lexicon[term]
    with open(index_file, 'r', encoding='utf-8') as f:
        f.seek(offset)
        line = f.readline()
        data = json.loads(line)
        return data[term]   # dict: {doc_id: {tf, important}}
    
SKIP_EXTENSIONS = {'.txt', '.sql', '.ff', '.csv', '.zip'}

def is_valid_url(url):
    for ext in SKIP_EXTENSIONS:
        if url.lower().endswith(ext):
            return False
    return True

def get_prefix(url):
    parsed = urlparse(url)
    parts = [p for p in parsed.path.split("/") if p]
    prefix = parsed.netloc

    if parts:
        prefix += "/" + parts[0]

    return prefix

def search(query, index_file="inverted_index.json", top_n=5):
    start_time = time.time()

    stems = tokenize_and_stem(query)
 
    if not stems:
        print("No valid query terms.")
        return
 
    # get postings for each term from disk
    candidate_sets = {}
    for term in stems:
        postings = get_postings_list(term, index_file)
        if postings is None:
            print(f"No results — term '{term}' not found in index.")
            return
        candidate_sets[term] = postings
    
    # --- Boolean AND: find docs that contain ALL query terms ---
    # Start with the posting list of the first term
    # Intersect all candidate sets (all keys are strings in JSON)
    common_doc_ids = None
    for term, postings in candidate_sets.items():
        doc_ids = set(postings.keys())
        if common_doc_ids is None:
            common_doc_ids = doc_ids
        else:
            common_doc_ids = common_doc_ids & doc_ids
 
    if not common_doc_ids:
        print("No documents matched all query terms.")
        return
 
    # --------- tf-idf scoring ---------:
    # Boosts the score if the term was found in an "important"
    # tag (h1, title, bold), to weight headers more heavily
    scores = {}
    for doc_id_str in common_doc_ids:
        score = 0.0
        for term, postings in candidate_sets.items():
            if doc_id_str not in postings:
                continue
 
            tf = postings[doc_id_str]["tf"]
            important = postings[doc_id_str].get("important", False)
            df = len(postings)  # number of docs containing this term
 
            # tf-idf formula
            tf_score = 1 + math.log(tf) if tf > 0 else 0
            idf_score = math.log(total_docs / df) if df > 0 else 0
            term_score = tf_score * idf_score
 
            # boost score for important words (title, h1-h3, bold)
            if important:
                term_score *= 2.0
 
            score += term_score
 
        scores[doc_id_str] = score
 
    # --- Rank and display top N results ---
    # Note: Many bad queries had several near-identical pages flooding in their top 5.
    #       Thus, we implemented a prefix-based deduplication to help ensure diversity and boost
    #       quality results. 
    #       (Bad queries included "course requirements," "office hours," "ics help desk," and "bren hall")
    ranked_all = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    seen_prefixes = set()

    ranked = []

    for doc_id_str, score in ranked_all:
        url = doc_id_map.get(doc_id_str, "Unknown URL")
        # Note: Many bad queries were flooded with raw unmeaningful data files like .txt, .sql, and.ff.
        #       Thus, we filtered such pages out of the results to improve quality in ranking.
        #       (Bad queries included "cs 121", "data structures," "python programming," "web crawling," and "fall 2020")
        if not is_valid_url(url):
            continue
        prefix = get_prefix(url)

        if prefix not in seen_prefixes:
            seen_prefixes.add(prefix)
            ranked.append((doc_id_str, score))

        if len(ranked) == top_n:
            break

    print(f"\nTop {top_n} results for '{query}':")
    for i, (doc_id_str, score) in enumerate(ranked, 1):
        url = doc_id_map.get(doc_id_str, "Unknown URL")
        print(f"  {i}. {url}  (score: {score:.4f})")
    
    elapsed = (time.time() - start_time) * 1000
    print(f"\nSearch completed in {elapsed:.2f} ms")

    print()
 
# --- Console prompt loop ---
if __name__ == "__main__":
    print("Search Engine — type your query and press Enter. Type 'quit' to exit.\n")
    while True:
        query = input("Query: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if query:
            search(query)
