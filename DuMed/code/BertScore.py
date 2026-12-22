#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import json
from bert_score import score
import csv
import torch
re3 = r"<CLS>(.*?)(?:<SEP>|<EOS>)"
import re

with open('bert_gptsetfm.csv', 'w', newline='', encoding='utf-8') as csvfile:
    fieldnames = ['sample_id', 'precision', 'recall', 'f1']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()

    sample_id=0
    with open('./res_setfm_gpt.csv', 'r', encoding='utf-8') as f_can,open('./chatgpt_800.json', 'r', encoding='utf-8') as f_ref:
        for line_ref,line_can in zip(f_ref,f_can):
            sample_id+=1
            if sample_id>0:
                dic=eval(line_ref)
            
                output = dic["answer_output"]
                output = output.replace("\n","")
                output = output.replace("<OOS>","<EOS>")
                output = output.replace(":","") + "<END>"
                ref_list= re.findall(re3,output)[0].split('\n')
             
                can_list=eval(line_can)
                
            
                P, R, F1 = score(can_list, ref_list, lang="en", verbose=True,model_type='bert-base-uncased',num_layers=12)
       
                writer.writerow({
                    'sample_id': sample_id,
                    'precision': P.mean().item(),
                    'recall': R.mean().item(),
                    'f1': F1.mean().item()
                })
    
                print(f"样本 {sample_id}: P={P.mean().item():.4f}, R={R.mean().item():.4f}, F1={F1.mean().item():.4f}")

