import tqdm
import json
import os
from milvus import default_server
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
input_jsonl  = os.path.join(project_root, 'data', 'jsonl', 'amazon_collection_us_first_200.jsonl')
milvus_data = os.path.join(project_root, 'data', 'milvus')
COLLECTION_NAME = "amazon_collection_us_bge"

try:
    default_server.stop()
except Exception:
    pass

print(f"Configurando o diretório de dados do Milvus para: {milvus_data}")
default_server.set_base_dir(milvus_data)
default_server.start()

try:
    connections.connect(
        host="127.0.0.1",
        port=default_server.listen_port
    )
    print("Conexão com o Milvus estabelecida.")

    if utility.has_collection(COLLECTION_NAME):
        print(f"Apagando coleção antiga: {COLLECTION_NAME}")
        utility.drop_collection(COLLECTION_NAME)

    print("Criando nova coleção...")
    DIMENSION = 1024
    fields = [
        FieldSchema(name = "id", dtype = DataType.VARCHAR, max_length=50, is_primary = True),
        FieldSchema(name = "embedding", dtype = DataType.FLOAT_VECTOR, dim = DIMENSION)
    ]
    schema = CollectionSchema(fields = fields, enable_dynamic_field = True)
    collection = Collection(name = COLLECTION_NAME, schema = schema)

    print("Criando índice...")
    index_params = {
        "metric_type": "L2",
        "index_type": "IVF_SQ8",
        "params": {"nlist": 256}
    }
    collection.create_index(field_name = "embedding", index_params = index_params)
    collection.load()
    print("Coleção carregada e pronta.")

    bge_m3_ef = BGEM3EmbeddingFunction(
        model_name = 'BAAI/bge-m3',
        device = 'cpu',
        use_fp16 = False
    )

    batch_size = 100
    batch_ids = []
    batch_contents = []

    with open(input_jsonl, 'r', encoding='utf-8') as fin:
        for line in tqdm.tqdm(fin, desc='Encoding BGE-M3 docs'):
            data = json.loads(line.strip())
            
            batch_ids.append(data['id'])
            batch_contents.append(data['contents'])
            
            if len(batch_ids) >= batch_size:
                embeddings_result = bge_m3_ef.encode_documents(batch_contents)
                dense_embeddings = embeddings_result['dense']
                
                insert_data = [batch_ids, dense_embeddings]
                collection.insert(insert_data)
                
                batch_ids = []
                batch_contents = []

    if batch_ids:
        embeddings_result = bge_m3_ef.encode_documents(batch_contents)
        dense_embeddings = embeddings_result['dense']
        insert_data = [batch_ids, dense_embeddings]
        collection.insert(insert_data)

    collection.flush()
    print(f"Total de produtos inseridos: {collection.num_entities}")

finally:
    print("Desligando o servidor Milvus...")
    default_server.stop()
    print("Servidor desligado.")