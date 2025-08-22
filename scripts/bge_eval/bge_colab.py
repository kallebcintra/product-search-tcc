# Este script foi utilizado para geração dos embeddings no ambiente do Google Colab

import tqdm
import json
import os
import shutil
import numpy as np
from milvus import default_server
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

from google.colab import drive
drive.mount('/content/drive', force_remount=True)

drive_project_root = '/content/drive/My Drive/datasets_tcc'
drive_input_jsonl  = os.path.join(drive_project_root, 'amazon_collection_us.jsonl')
drive_milvus_output_zip = os.path.join(drive_project_root, 'milvus_data_bge.zip')

local_input_jsonl = '/content/amazon_collection_us.jsonl'
local_milvus_data = '/content/milvus_data'
COLLECTION_NAME = "amazon_collection_us_bge"

print(f"Copiando {drive_input_jsonl} para o ambiente local...")
shutil.copy(drive_input_jsonl, local_input_jsonl)
print("Cópia concluída.")

if os.path.exists(local_milvus_data):
    shutil.rmtree(local_milvus_data)
os.makedirs(local_milvus_data, exist_ok=True)


try:
    default_server.stop()
except Exception:
    pass

print(f"Configurando o diretório de dados do Milvus para: {local_milvus_data}")
default_server.set_base_dir(local_milvus_data)
default_server.start()

try:
    connections.connect(host="127.0.0.1", port=default_server.listen_port)
    print("Conexão com o Milvus estabelecida.")

    if utility.has_collection(COLLECTION_NAME):
        utility.drop_collection(COLLECTION_NAME)

    print("Criando nova coleção...")
    schema = CollectionSchema(
        fields=[
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=50, is_primary=True),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=1024)
        ],
        enable_dynamic_field=True
    )
    collection = Collection(name=COLLECTION_NAME, schema=schema)

    print("Criando índice...")
    index_params = {"metric_type": "L2", "index_type": "IVF_SQ8", "params": {"nlist": 1024}}
    collection.create_index(field_name="embedding", index_params=index_params)
    collection.load()
    print("Coleção carregada e pronta.")

    print("Inicializando BGE-M3 na GPU com FP16...")
    bge_m3_ef = BGEM3EmbeddingFunction(
        model_name='BAAI/bge-m3',
        device='cuda',
        use_fp16=True
    )

    batch_size = 1024
    batch_ids, batch_contents = [], []

    print(f"Iniciando ingestão com batch size de {batch_size}...")
    with open(local_input_jsonl, 'r', encoding='utf-8') as fin:
        for line in tqdm.tqdm(fin, desc='Encoding BGE-M3 docs', mininterval=1.0):
            data = json.loads(line.strip())
            batch_ids.append(data['id'])
            batch_contents.append(data['contents'])

            if len(batch_ids) >= batch_size:
                embeddings_result = bge_m3_ef.encode_documents(batch_contents)

                dense_embeddings_fp32 = np.array(embeddings_result['dense'], dtype=np.float32)

                collection.insert([batch_ids, dense_embeddings_fp32])
                batch_ids, batch_contents = [], []

    if batch_ids:
        embeddings_result = bge_m3_ef.encode_documents(batch_contents)

        dense_embeddings_fp32 = np.array(embeddings_result['dense'], dtype=np.float32)

        collection.insert([batch_ids, dense_embeddings_fp32])

    print("Aguardando finalização da inserção (flush)...")
    collection.flush()
    print(f"Total de produtos inseridos: {collection.num_entities}")

finally:
    print("Desligando o servidor Milvus...")
    default_server.stop()
    print("Servidor desligado.")


print(f"\nCompactando a pasta de dados '{local_milvus_data}'...")
shutil.make_archive(
    base_name='/content/milvus_data_bge',
    format='zip',
    root_dir=local_milvus_data
)
print("Compactação concluída.")

print(f"Movendo o arquivo zip para: {drive_milvus_output_zip}")
shutil.move('/content/milvus_data_bge.zip', drive_milvus_output_zip)
print("Processo finalizado! Seus dados do Milvus estão salvos no Google Drive.")