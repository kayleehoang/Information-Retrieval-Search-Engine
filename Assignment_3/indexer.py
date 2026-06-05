from collections import defaultdict     # use for inverted indexes
from bs4 import BeautifulSoup           # use to parse HTML
from nltk.stem import PorterStemmer     # use for stemming
from urllib.parse import urldefrag      # use to ignore fragments
import heapq        # use for k-way merge
import re           # use to tokenize
import os           # use to traverse directories and find files
import json         # use to save index files and opening files

class Indexer:
    def __init__(self, dataset_path, index_file, doc_id_map_file):
        self.dataset_path = dataset_path        # path to dataset folder 
        self.index_file = index_file            # output index file
        self.doc_id_map_file = doc_id_map_file

        self.stemmer = PorterStemmer()
        self.doc_id_map = {}                     # maps doc_id to URL
        self.doc_id = 0

        self.partial_index = defaultdict(dict)
        self.dump_size = 10000 # dumps 10k documents every time
        self.processed_docs = 0
        self.part_num = 0

        self.seen_urls = set()  # for duplicate url prevention

    def start(self):    # walks through dataset folder and processes each file to build partial indexes
        for root, dirs, files in os.walk(self.dataset_path):   # developer/DEV/domain_file
            for file in files:
                file_path = os.path.join(root, file)
                self._process_file(file_path)

        if self.partial_index:
            self._dump_partial_index()
            self.partial_index.clear()

        self._merge_indexes() 

    # ---------URL De-Duplication---------:
    # Ignores fragments and checking seen_urls to ensure we don't
    # index the same content multiple times, reducing index size
    def _process_file(self, file_path):  # handles one file
        try:
            with open(file_path, "r", encoding='utf-8', errors='ignore') as f:
                file = json.load(f)
            url, _ = urldefrag(file["url"])  # ignore URL fragments
            content = file["content"]
        except Exception:
            return
        
        if url in self.seen_urls: 
            return
        
        self.seen_urls.add(url);

        self.doc_id += 1
        self.doc_id_map[self.doc_id] = url

        stemmed_tokens, important_words = self._extract_text(content)

        tf = self._get_tf(stemmed_tokens)

        for token, freq in tf.items():
            self.partial_index[token][self.doc_id] = {
                "tf": freq,
                "important": token in important_words
            }

        self.processed_docs += 1

        if self.processed_docs % self.dump_size == 0:
            self._dump_partial_index()
            self.partial_index.clear()

    def _tokenize(self, text):   # returns token list with applied stemming
        words = re.findall(r"[a-zA-Z0-9]+", text.lower())

        stemmed_tokens = []

        for w in words:
            stemmed_tokens.append(self.stemmer.stem(w))
        
        return stemmed_tokens

    def _dump_partial_index(self):  # dumps partial index sorted by term, one line per term
        file_name = f"partial_index_part{self.part_num}.jsonl"

        with open(file_name, "w", encoding="utf-8") as f:
            for term in sorted(self.partial_index.keys()):
                f.write(json.dumps({term: self.partial_index[term]}) + "\n")

        self.part_num += 1
    
    def _merge_indexes(self):
        part_files = sorted(
            fn for fn in os.listdir(".")
            if fn.startswith("partial_index_part") and fn.endswith(".jsonl")
        )

        # Open all partial files; each is already sorted by term.
        file_handles = [open(fn, "r", encoding="utf-8") for fn in part_files]

        # current[i] = (term, postings_dict) for the line most recently read from file i.
        current = {}
        heap = []  # (term, file_index) — file_index breaks ties so dicts are never compared
        for i, fh in enumerate(file_handles):
            line = fh.readline()
            if line.strip():
                data = json.loads(line)
                term = next(iter(data))
                current[i] = (term, data[term])
                heapq.heappush(heap, (term, i))

        lexicon = {}
        with open(self.index_file, "w", encoding="utf-8") as out:
            while heap:
                min_term, idx = heapq.heappop(heap)
                merged_postings = dict(current[idx][1])

                # Advance the file we just consumed.
                line = file_handles[idx].readline()
                if line.strip():
                    data = json.loads(line)
                    next_term = next(iter(data))
                    current[idx] = (next_term, data[next_term])
                    heapq.heappush(heap, (next_term, idx))

                # ----K-Way merge using heapq----:
                # Doesn't load the whole index. Keeps one line from each partial file in memory
                # Uses min-heap of the next terms form each partial index file
                while heap and heap[0][0] == min_term:
                    _, idx2 = heapq.heappop(heap)
                    merged_postings.update(current[idx2][1])

                    line = file_handles[idx2].readline()
                    if line.strip():
                        data = json.loads(line)
                        next_term = next(iter(data))
                        current[idx2] = (next_term, data[next_term])
                        heapq.heappush(heap, (next_term, idx2))

                lexicon[min_term] = out.tell()
                out.write(json.dumps({min_term: merged_postings}) + "\n")

        for fh in file_handles:
            fh.close()

        with open("lexicon.json", "w", encoding="utf-8") as f:
            json.dump(lexicon, f, indent=2)
        with open(self.doc_id_map_file, "w", encoding="utf-8") as f:
            json.dump(self.doc_id_map, f, indent=2)

        for fn in part_files:
            try:
                os.remove(fn)
            except OSError:
                pass

    def _get_tf(self, tokens):  # returns dict of token term frequencies
        tf = {}

        for t in tokens:
            if t in tf:
                tf[t] += 1
            else:
                tf[t] = 1
        
        return tf

    # --- HTML content parsing and important word extraction ---:
    # Uses BeautifulSoup to strip noise (script, style tags)
    # and extract important words in titles and headers to boost their scores later
    def _extract_text(self, html_content):   # extracts text from HTML content
        soup = BeautifulSoup(html_content, "lxml")

        # removes noise elements
        for tag in soup(["script", "style"]):
            tag.decompose()

        # extracts important words in titles 
        important_words = set()

        for tag in soup.find_all(["title", "h1", "h2", "h3", "b", "strong"]):
            tag_text = tag.get_text(" ", strip=True)
            for word in self._tokenize(tag_text):
                important_words.add(word)
        
        text = soup.get_text(" ", strip=True)
        stemmed_tokens = self._tokenize(text)    # get stemmed tokens from file

        return stemmed_tokens, important_words

if __name__ == "__main__":
    dataset_path = "developer/DEV"
    index_file = "inverted_index.json"
    doc_id_map_file = "doc_id_map.json"

    indexer = Indexer(dataset_path, index_file, doc_id_map_file)
    indexer.start()