import json
import os

def get_index_stats(index_file, doc_id_map_file):
    unique_tokens = 0

    with open(doc_id_map_file, 'r', encoding='utf-8') as f:
        doc_map = json.load(f)
        num_docs = len(doc_map)

    # Calculate unique tokens by counting lines in the index file
    with open(index_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                unique_tokens += 1
                
    size_kb = os.path.getsize(index_file) / 1024
    
    print(f'Indexed documents: {num_docs}')
    print(f'Unique tokens:     {unique_tokens}')
    print(f'Index size:        {size_kb:.1f} KB')

if __name__ == "__main__":
    get_index_stats('inverted_index.json', 'doc_id_map.json')