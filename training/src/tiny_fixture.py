"""Synthetic fixtures for invoking the unmodified upstream CLI on CPU."""
from pathlib import Path
import json
import torch
from transformers import PaliGemmaConfig
from colpali_engine.models import ColPali


def make_model():
    torch.manual_seed(20261116); torch.set_num_threads(4)
    cfg=PaliGemmaConfig(vision_config=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=4,image_size=224,patch_size=14),
        text_config=dict(vocab_size=512,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=4,num_key_value_heads=1,head_dim=8,pad_token_id=0,bos_token_id=2,eos_token_id=1),
        projection_dim=32,hidden_size=32,image_token_index=511,pad_token_id=0)
    return ColPali(cfg)


class TinyProcessor:
    def process_images(self,images):
        ids=torch.tensor([[511]*256+[2,9,10,1] for _ in images])
        return dict(input_ids=ids,attention_mask=torch.ones_like(ids),pixel_values=torch.stack(images))
    def process_queries(self,queries,max_length=50):
        ids=torch.tensor([[2,30+int(q),42+int(q),0,1] for q in queries])
        return dict(input_ids=ids,attention_mask=torch.ones_like(ids))
    def save_pretrained(self,path):
        Path(path,'tiny_processor.json').write_text(json.dumps({'synthetic':True}))


def make_dataset():
    generator=torch.Generator().manual_seed(20261116)
    rows=[dict(query=str(i),image=torch.randn(3,224,224,generator=generator)) for i in range(4)]
    return {'train':rows,'test':rows}
