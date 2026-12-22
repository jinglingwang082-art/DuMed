#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
import requests 

def get_embedding(text, model="bge-m3"):
    """获取文本嵌入向量（仅支持单个字符串输入）"""
    try:
        response = requests.post(
            "http://localhost:11434/api/embeddings", 
            json={"model": model, "prompt": text}, 
            timeout=30  
        )
        response.raise_for_status()  
        embedding = response.json()["embedding"]
        return np.array(embedding)  
    except Exception as e:
        print(f"获取嵌入向量时出错（输入：{text}）: {e}")
        raise 

def cosine_similarity_manual(x, y):
  
    x = x.reshape(1, -1) 
    y = y.reshape(1, -1) 
    dot_product = np.dot(x, y.T)  
    norm_x = np.linalg.norm(x, axis=-1) 
    norm_y = np.linalg.norm(y, axis=-1)  
    sim = dot_product / (norm_x[:, np.newaxis] * norm_y + 1e-8)
    return sim.item()

def medical_entity_list_similarity(list1, list2, sim_threshold=0.8):

    def is_match(a, B):
        if not B:  
            return False
        
        a_emb = get_embedding(a) 
        
        B_embs = []
        for b_entity in B:  
            b_emb = get_embedding(b_entity)  
            B_embs.append(b_emb)
        B_embs = np.array(B_embs)  
        
        sims = []
        for b_emb in B_embs:
            sim = cosine_similarity_manual(a_emb, b_emb)
            sims.append(sim)

        return np.max(sims) >= sim_threshold
    
   
    intersection = []
    for entity in list_a:  
    
        if is_match(entity, list_b) and entity not in intersection:
            intersection.append(entity) 
    
  
    union = list(set(list1 + list2))  
    
    
    if len(union) == 0:  
        return 1.0  
    return len(intersection) / len(union)

with open('./setf_gpt_531.csv','r',encoding='utf-8') as f_k,open('./gold_anskey.csv','r',encoding='utf-8') as f_g:
    for list_a,line_b in zip(f_k,f_g):
        similarity = medical_entity_list_similarity(list_a, list_b)
        print(f"列表相似度: {similarity:.4f}")

