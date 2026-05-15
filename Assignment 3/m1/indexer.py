from collections import defaultdict     # use for inverted indexes
from bs4 import BeautifulSoup           # use to parse HTML
from nltk.stem import PorterStemmer     # use for stemming
from urllib.parse import urldefrag      # use to ignore fragments
import re           # use to tokenize
import os           # use to traverse directories and find files
import json         # use to save index files and opening files

class Indexer:
    def __init__(self, dataset_path, index_file):
        self.dataset_path = dataset_path        # path to dataset folder 
        self.index_file = index_file            # output index file

        self.stemmer = PorterStemmer()
        self.inverted_index = defaultdict(dict)
        self.doc_id_map = {}                     # maps doc_id to file path 
        self.doc_count = 0

    def start(self):    # walks through dataset folder and processes each file

    def process_file(self, file_path):  # handles one file

    def extract_text(self, html_content):   # extracts text from HTML content
    
    def tokenize(self, text):   # returns token list with applied stemming
        words = re.findall(r"[a-zA-Z0-9]+", text.lower())

        stemmed_tokens = []

        for w in words:
            stemmed_tokens.append(self.stemmer.stem(w))
        
        return stemmed_tokens

    def update_index(self, tokens, doc_id):   # updates inverted index with tokens from a document

    def dump_index(self):   # dumps inverted index to disk and save output JSON file

