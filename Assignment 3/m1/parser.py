from collections import defaultdict     # use for inverted indexes
from bs4 import BeautifulSoup           # use to parse HTML
from nltk.stem import PorterStemmer     # use for stemming
import re           # use to tokenize
import os           # use to traverse directories and find files
import json         # use to save index files and opening files

class Indexer:
    def __init__(self, dataset_path, index_file):
        self.dataset_path = dataset_path        # path to dataset folder 
        self.index_file = index_file            # output index file

        self.stemmer = PorterStemmer()
        self.inverted_index = defaultdict(dict)
        sekf.doc_count = 0

    def start(self):    # walks through dataset folder and proccesses each file

    def process_file(self, file_path):  # handles one file
    
    def tokenize(self, text):   # returns token list with applied stemming
        words = re.findall(r"[a-zA-Z0-9]+", text.lower())

        stemmed_tokens = []

        for w in words:
            stemmed_tokens.append(self.stemmer.stem(w))
        
        return stemmed_tokens

    def dump_index(self):   # dumps inverted index to disk and save output JSON file

