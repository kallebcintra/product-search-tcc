import os
import json
import numpy as np
from tqdm import tqdm
from sklearn.metrics import ndcg_score
from pyserini.search.lucene import LuceneImpactSearcher
from splade_query_encoder import ManualQueryEncoder

# ==================== Configurações ====================

DEVICE = 'cpu'

INDEX_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'indexes', 'amazon_us_splade_2000')
)

QUERIES_FILE = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'jsonl_splade_2000', 'queries_test_2000.jsonl')
)

MAX_RESULTS = 40

GAIN_MAP = {
    'E':1.0, 
    'S':0.1, 
    'C':0.01, 
    'I':0.0
}

# ==================== Funções Auxiliares ====================

def load_queries():
    """
    Carrega o JSON com cada query contendo:
      - id
      - text
      - relevant: lista de {'pid', 'label'}
    """
    with open(QUERIES_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


def init_searcher():
    """Inicia o LuceneImpactSearcher com encoder manual SPLADE-v2."""
    encoder = ManualQueryEncoder('naver/splade_v2_distil', DEVICE)
    return LuceneImpactSearcher(INDEX_DIR, encoder)

# ==================== Pipeline de Avaliação ====================

def evaluate():
    queries  = load_queries()
    searcher = init_searcher()
    ndcg_scores = []

    for q in tqdm(queries, desc='Avaliação SPLADE'):
        text = q['text']
        relevant = {rel['pid']: rel['label'] for rel in q['relevant']}

        hits = searcher.search(text, k = MAX_RESULTS)

        if len(hits) < 2:
            continue

        y_true = [GAIN_MAP.get(relevant.get(hit.docid, 'I'), 0.0) for hit in hits]
        y_score = [hit.score for hit in hits]
        
        ndcg = ndcg_score([y_true], [y_score], k = MAX_RESULTS)
        ndcg_scores.append(ndcg)

    print(f"Mean nDCG@{MAX_RESULTS}: {np.mean(ndcg_scores):.4f}")

if __name__ == '__main__':
    evaluate()

