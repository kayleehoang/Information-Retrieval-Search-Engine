from collections import defaultdict     # use for inverted indexes
from bs4 import BeautifulSoup           # use to parse HTML
from nltk.stem import PorterStemmer     # use for stemming
from urllib.parse import urldefrag      # use to ignore fragments
import re           # use to tokenize
import os           # use to traverse directories and find files
import json         # use to save index files and opening files

class Indexer:
    def __init__(self, dataset_path, index_file, doc_id_map_file):
        self.dataset_path = dataset_path        # path to dataset folder 
        self.index_file = index_file            # output index file
        self.doc_id_map_file = doc_id_map_file

        self.stemmer = PorterStemmer()
        self.inverted_index = defaultdict(dict)
        self.doc_id_map = {}                     # maps doc_id to URL
        self.doc_id = 0

        self.partial_index = defaultdict(dict)
        self.dump_size = 10000 # dumps 10k documents every time
        self.processed_docs = 0
        self.part_num = 0

        self.seen_urls = set()  # for duplicate url prevention

    def start(self):    # walks through dataset folder and processes each file
        for root, dirs, files in os.walk(self.dataset_path):   # developer/DEV/domain_file
            for file in files:
                file_path = os.path.join(root, file)
                self._process_file(file_path)

        if self.partial_index:
            self._dump_partial_index()
            self.partial_index.clear()

        self._merge_indexes() 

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

    def _dump_partial_index(self):  # dumps partial index
        file_name = f"partial_index_part{self.part_num}.json"

        with open(file_name, "w") as f:
            json.dump(self.partial_index, f, indent=2)
        
        self.part_num += 1
    
    def _merge_indexes(self): 
        # find partial index files in current directory
        part_files = []
        for filename in os.listdir('.'):
            if not filename.startswith('partial_index_part'):
                continue

            if not filename.endswith('.json'):
                continue

            part_files.append(filename)

        part_files.sort()

        for filename in part_files:
            with open(filename, 'r', encoding='utf-8') as f:
                part = json.load(f)

            for term, postings in part.items():
                # ensure term entry exists
                if term not in self.inverted_index:
                    self.inverted_index[term] = {}

                # convert doc_id back to int
                for doc_id_str, meta in postings.items():
                    doc_id = int(doc_id_str)
                    self.inverted_index[term][doc_id] = meta

        # remove partial files after merge
        for filename in part_files:
            try:
                os.remove(filename)
            except OSError:
                pass
 
        # write final inverted index and doc_id map
        self._dump_info()

    def _dump_info(self):   
        # dumps inverted index to disk and save output JSON file
        with open(self.index_file, "w") as f:
            json.dump(self.inverted_index, f)

        # dumps docIDs and their respective urls
        with open(self.doc_id_map_file, "w") as f:
            json.dump(self.doc_id_map, f)

    def _get_tf(self, tokens):  # returns dict of token term frequencies
        tf = {}

        for t in tokens:
            if t in tf:
                tf[t] += 1
            else:
                tf[t] = 1
        
        return tf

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