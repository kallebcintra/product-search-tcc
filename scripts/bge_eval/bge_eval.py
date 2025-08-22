import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import ndcg_score
from collections import defaultdict

from milvus import default_server
from pymilvus import connections, Collection, utility
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

COLLECTION_NAME = "amazon_collection_us_bge"
MODEL_NAME = 'BAAI/bge-m3'
MAX_RESULTS = 40
GAIN_MAP = {
    'E': 1.0, 'S': 0.1, 'C': 0.01, 'I': 0.0
}
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'shopping_queries_dataset')
MILVUS_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'milvus')

def load_test_data():
    ex_pq = os.path.join(DATA_DIR, 'shopping_queries_dataset_examples.parquet')
    pr_pq = os.path.join(DATA_DIR, 'shopping_queries_dataset_products.parquet')
    df_ex_full = pd.read_parquet(ex_pq)
    print("Carregando o dataset de exemplos completo para avaliação.")
    df_pr = pd.read_parquet(pr_pq)
    df = pd.merge(df_ex_full, df_pr, on=['product_locale', 'product_id'], how='left')
    df_test = df[(df['product_locale'].str.lower()=='us') & (df['small_version']==1) & (df['split']=='test')].copy()
    if df_test.empty:
        print("AVISO: Após filtrar o dataset completo, nenhuma query do 'split' de 'test' foi encontrada.")
    return df_test

def build_queries_ground_truth(df_test):
    q2l = defaultdict(dict)
    q_text = {}
    for _, row in df_test.iterrows():
        qid = str(row['query_id'])
        q_text[qid] = row['query']
        q2l[qid][str(row['product_id'])] = row['esci_label']
    queries = list(set([(qid, q_text[qid]) for qid in q_text]))
    return queries, q2l

def init_milvus_resources():
    print("Iniciando e configurando o servidor Milvus...")
    default_server.set_base_dir(MILVUS_DATA_DIR)
    default_server.start()
    connections.connect(host="127.0.0.1", port=default_server.listen_port)
    print("Conexão com Milvus estabelecida.")
    if not utility.has_collection(COLLECTION_NAME):
        raise Exception(f"A coleção '{COLLECTION_NAME}' não foi encontrada. Execute o script de ingestão primeiro.")
    collection = Collection(name=COLLECTION_NAME)
    print("Carregando coleção na memória...")
    collection.load()
    print(f"Coleção '{COLLECTION_NAME}' carregada com {collection.num_entities} entidades.")
    embedding_fn = BGEM3EmbeddingFunction(model_name=MODEL_NAME, device='cpu', use_fp16=False)
    return collection, embedding_fn

def evaluate():
    try:
        print("Verificando e parando qualquer servidor Milvus residual...")
        default_server.stop()
        print("Ambiente limpo. Nenhum servidor residual encontrado ou servidor parado com sucesso.")
    except Exception:
        pass

    print("Carregando dados de teste...")
    df_test = load_test_data()
    queries, q2l = build_queries_ground_truth(df_test)

    if not queries:
        print("Nenhuma query válida encontrada para avaliação. Encerrando.")
        return

    print(f"Dados carregados. {len(queries)} queries únicas para avaliar.")
    collection, embedding_fn = None, None
    try:
        collection, embedding_fn = init_milvus_resources()
        ndcg_scores, latencies = [], []
        search_params = {"metric_type": "L2", "params": {"nprobe": 16}}

        for qid, text in tqdm(queries, desc='Avaliando BGE-M3 com Milvus'):
            query_embedding = embedding_fn.encode_queries([text])['dense']
            start_time = time.perf_counter()
            hits = collection.search(
                data=query_embedding, anns_field="embedding",
                param=search_params, limit=MAX_RESULTS, output_fields=["id"]
            )
            end_time = time.perf_counter()
            latencies.append((end_time - start_time) * 1000.0)
            query_hits = hits[0]
            if len(query_hits) < 2:
                continue
            rel_map = q2l[qid]
            y_true = [GAIN_MAP.get(rel_map.get(hit.id, 'I'), 0.0) for hit in query_hits]
            y_score = [-hit.distance for hit in query_hits]
            ndcg_scores.append(ndcg_score([y_true], [y_score], k=MAX_RESULTS))

        print("\n================== RESULTADOS DA AVALIAÇÃO ==================")
        if ndcg_scores:
            print(f"Mean nDCG@{MAX_RESULTS}: {np.mean(ndcg_scores):.4f}")
            print(f"Mean Latency: {np.mean(latencies):.2f} ms")
        else:
            print("Nenhuma query foi avaliada com sucesso.")
        print("=============================================================")
    finally:
        if 'default_server' in locals() and default_server.is_healthy():
            print("Desligando o servidor Milvus...")
            default_server.stop()
            print("Servidor desligado.")

if __name__ == '__main__':
    evaluate()
