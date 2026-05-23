import json, os

idx = json.load(open('inverted_index.json'))
doc_map = json.load(open('doc_id_map.json'))
size_kb = os.path.getsize('inverted_index.json') / 1024

print(f'Indexed documents: {len(doc_map)}')
print(f'Unique tokens:     {len(idx)}')
print(f'Index size:        {size_kb:.1f} KB')
