#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from ollama import chat
from ollama import ChatResponse
from py2neo import Graph, Node, Relationship
from neo4j import GraphDatabase
import requests
import numpy as np
import json
from collections import Counter
import csv
import ast
import pandas as pd


username="neo4j"
password="your passwprd"

def get_entinum(entity_name: str):
    #获得实体在neo4j中的数量
    query = """
    MATCH (n:my_entity {name: $entity_name})
    RETURN COUNT(n) AS count
    """
    result = session.run(query, entity_name=entity_name)
    record = result.single()
    count = record["count"] if record else 0
    return count

def get_embedding(text, model = "bge-m3"):
    #获取文本嵌入向量
    try:
        response = requests.post(
            "http://localhost:11434/api/embeddings",
            json={"model": model, "prompt": text},
            timeout=30
        )
        response.raise_for_status()
        return response.json()['embedding']
    except Exception as e:
        print(f"获取嵌入向量时出错: {e}")
        raise


def get_entikg(enlist: list[str]):
    match_entity=set()
    enlist=enlist[0].split(',')
    for entity in enlist:
        entity=entity.replace(' ','_')
        cypher="""
        MATCH(n:my_entity)
        WHERE toLower(n.name)=toLower($entity) 
        RETURN n.name AS name
        """
        result = session.run(cypher, entity=entity)
        record = result.single()
        if record:
            match_entity.add(record['name'])
        else:
            en_embedding=get_embedding(entity)
            query_1 = """
            CALL db.index.vector.queryNodes('myentity_embeddings_index',20, $query_embedding)
            YIELD node, score
            RETURN node.name AS name,score AS similarity
            ORDER BY score DESC
            """
            result=session.run(query_1,query_embedding=en_embedding)
            for record in result:
                if record['similarity']>=0.9: 
                    match_entity.add(record['name'])
                else:
                    core_words = entity.split('_')
                    regex_parts = []

                    for i, word in enumerate(core_words):
                        word_part = f"[A-Za-z]{{0,2}}{word}[A-Za-z]{{0,2}}"
                        regex_parts.append(word_part)

                        if i < len(core_words) - 1:
                            regex_parts.append(r"[- ]?")  
                    regex_pattern = f"(?i)^({''.join(regex_parts)})$" 
                 
                    query_2 = """
                    MATCH(n:my_entity)
                    WHERE n.name =~ $pattern 
                    WITH n
                    CALL db.index.vector.queryNodes('myentity_embeddings_index', 50, $query_embedding) 
                    YIELD node, score
                    #WHERE node = n AND score > 0.8  
                    RETURN node.name AS name, score AS similarity
                    ORDER BY score DESC
                    """
                    result = session.run(query_2, pattern=regex_pattern, query_embedding=en_embedding)
                    for record in result:
                        if record:
                            name=record["name"]
                            match_entity.add(name)
    return match_entity
             
def cosine_similarity_manual(x, y):
    x = x.reshape(1, -1)
    y = y.reshape(1, -1)
    dot_product = np.dot(x, y.T)
    norm_x = np.linalg.norm(x, axis=-1)
    norm_y = np.linalg.norm(y, axis=-1)
    sim = dot_product / (norm_x[:, np.newaxis] * norm_y)
    return sim

#获得核心实体三元组集
def get_triples(enlist:list[str]):
    triples=[]
    count_all= Counter() 
    seek=set()
    for i in range(len(enlist)):
        source_entity = enlist[i]
        #print(source_entity)
        cypher = f"""
            MATCH (a:my_entity)-[r:has_symptom]->(b:my_entity)
            WHERE a.name = $source  
            RETURN COUNT(*) > 0 AS hasSymptom  
            """
        result = session.run(cypher,source=source_entity)
        record = result.single()
        #print(record)
        if record['hasSymptom']:
            #ask
            cypher = f"""
                MATCH (a:my_entity)-[r]->(b:my_entity)
                WHERE a.name = $source  
                RETURN a.name as head,type(r) as relation, b.name as tail
                """
            result = session.run(cypher,source=source_entity)
            for record in result:
                if(record):
                    if (record["tail"] not in enlist) and (record["relation"] != 'possible_disease'):
                        triple={(record["head"],record["relation"],record["tail"])}
                        seek.add(record['head']+"->"+record['relation'])
    #print(seek)
    return triples 

#潜在三元组集合
def get_triples2(enlist:list[str]):
    triples_2=set()
    twoples_2=set()
    count_all= Counter() 
    query_emd=np.array(get_embedding(query))
    
    for i in range(len(enlist)):
        source_entity = enlist[i]           
        for j in range(i + 1, len(enlist)):
            target_entity = enlist[j]      
            cypher_2 = f"""
             MATCH (d:my_entity)-[]-(c)-[r:has_symptom]->()  
             MATCH (c)-[]-(e:my_entity)
             where d.name=$source and e.name=$target 
             RETURN d.name, e.name, COUNT(DISTINCT c) AS 中间实体数量, COLLECT(DISTINCT c.name) AS 中间实体列表
             """
            result_2 = session.run(cypher_2,source=source_entity,target=target_entity)
            for record in result_2:
                if(record):
                    count=Counter(record['中间实体列表'])
                    count_all+=count
                    
    if(count_all.values()):
        max_count = max(count_all.values())
        top_elements = [key for key, value in count_all.items() if value == max_count]
        
        if top_elements is not None:
            if len(top_elements)==1: top_element= top_elements[0]
            else:
                max_sim = -1.0
                for element in top_elements:
                    ele_emd=np.array(get_embedding(element))
                    cos_sim=cosine_similarity_manual(query_emd,ele_emd)
                    if cos_sim>max_sim:
                        max_sim = cos_sim
                        top_element = element
            
            cypher_3 = f"""
                     MATCH (a:my_entity)-[r]->(b:my_entity)
                     WHERE a.name = $source  
                     RETURN a.name as head,type(r) as relation, b.name as tail 
                     """
            result_2 = session.run(cypher_3,source=top_element)
            for record in result_2:
                if(record["relation"]!='possible_disease'):
                    twoples_2.add(record["head"]+"->"+record["relation"])
    #print(twoples_2)
    max_sim2=-1.0  
    top_relation=None
    for i in twoples_2:
        twople_emd=np.array(get_embedding(str(i)))
        cos_sim=cosine_similarity_manual(query_emd,twople_emd)
        if cos_sim>max_sim2:
            max_sim2 = cos_sim
            top_relation = i
    
    if top_relation is not None:
        enti,rel=top_relation.split('->')
        cypher_4 = f"""
                MATCH (a:my_entity)-[r]->(b:my_entity)
                WHERE a.name = $source and type(r)=$rel  
                RETURN a.name as head,type(r) as relation, b.name as tail  
                     """
        result_4 = session.run(cypher_4,source=enti,rel=rel)
        for record4 in result_4:
            if record4:triples_2.add(record4["head"]+'->'+record4["relation"]+'->'+record4["tail"])
    return triples_2

def seek_rel(seek):
    #llm探索关系
    prompt = f"""
You are a knowledge graph explorer. Please select the medical tuples needed to answer the given patient inpiut from the following 
medical tuples. Note that you should only output the total tuples that need to be selected. Do not output any reasons.
patient input：{query}
medical tuples：{seek}
output：[tuples you selected]
for example:
['Panic_disorder->has_symptom','Panic_disorder->need_medical_test']
      """
    response: ChatResponse = chat(model='llama3.1', messages=[
              {
                  'role': 'user',
                 'content':prompt,
              }],
              options={
                "temperature": 0,
                "top_p": 0.9,
                "repeat_penalty": 1.2,
                "num_ctx": 8192 
            })
    res = response['message']['content'].replace('\n', '')       
    return res

#1.上传EKG
graph = Graph("bolt://localhost:7687", auth=(username,password))
# read triples
df = pd.read_csv('./train.txt', sep='\t', header=None, names=['head', 'relation', 'tail'])
for index, row in df.iterrows():
    
    start_node = Node("my_entity", name=row["head"])
    end_node = Node("my_entity", name=row["tail"])
    relation = Relationship(start_node, row["relation"], end_node)
    graph.merge(start_node, "my_entity", "name")
    graph.merge(end_node, "my_entity", "name")

    # 创建关系
    graph.create(relation)

#2.实体抽取
re3 = r"<CLS>(.*?)<SEP>"
with open("./chatgpt.json", "r") as f:
    for line in f.readlines():
        x = json.loads(line)
        input = x["qustion_output"]
        input = input.replace("\n","")
        input = input.replace("<OOS>","<EOS>")
        input = input.replace(":","") + "<END>"
        question = re.findall(re3,input)[0]

        prompt = f"""
    Suppose you are a medical entity recognition model. Please extract medical entities such as diseases, symptoms, drugs, and medical test items from the following content. 
    Output in one sentence.               
    For example:
    Input：Doctor, I have been experiencing sudden and frequent panic attacks. I don't know what to do.
    Output:panic attacks,Frequent panic attacks, Sudden panic attacks
    ######
    Input：{question}
    """
        response: ChatResponse = chat(model='llama3.1', messages=[
            {
                'role': 'user',
                'content':prompt,
             }],
            options={
                "temperature": 0,
                "top_p": 0.9,
                "repeat_penalty": 1.2,
                "num_ctx": 4096 
        })
        res = response['message']['content'].replace('\n', '').split('\n')

#3.实体链接 and core and potential triples get 
with open('./gptner.csv', 'r', encoding='utf-8') as f:
    for line_en in f:
        entilist=eval(line_en)
        maten_gpt=get_entikg(entilist)
        #kgtriples=get_triples(match_entilist)
        kgtriples=get_triples2(match_entilist)

with open('./chatgpt_531.json', 'r', encoding='utf-8') as f, open('./set1m_gpt_531.csv','r',encoding='utf-8') as f_k:
    for line,line_t in zip(f.readlines(),f_k):
        dic_q=json.loads(line)
        input_text = dic_q["qustion_output"]
        matches = re.findall(re3, input_text)
        query = matches[0]
        triples=eval(line_t)
  
        prompt = f"""
You are an excellent AI doctor. Please answer the patient input based on the following medical knowledge(head entity->relation->tail entity), 
which contains disease diagnosis, medical test, and drug recommendations.
medical knowledge：{triples}
patient input：{query}
              """
        response: ChatResponse = chat(model='llama3.1', messages=[
                    {
                        'role': 'user',
                        'content':prompt,
                     }],
                    options={
                    "temperature": 0,
                    "top_p": 0.9,
                    "repeat_penalty": 1.2,
                    "num_ctx": 8192 
                    })
        res = response['message']['content'].replace('\n', '').split('\n')
        print(res)

