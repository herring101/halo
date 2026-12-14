"""Fold dense BF16 LoRA deltas into the stored base layout. Reject unaccounted keys."""
import json,shutil
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file

def fold(base,adapter,target,arch,strength=1.0):
    meta=json.loads((adapter/'adapter_config.json').read_text())
    assert meta['peft_type']=='LORA' and not any(meta.get(k) for k in ('use_dora','use_rslora','rank_pattern','alpha_pattern','fan_in_fan_out'))
    assert 0 < strength <= 1
    scale=meta['lora_alpha']/meta['r'] * strength
    idx=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
    def key(module,ending):
        name=module.removeprefix('base_model.model.')
        variants=[name,name.replace('model.language_model.','language_model.model.'),name.replace('model.layers.','backbone.layers.')]
        hits={n+ending for n in variants if n+ending in idx}
        assert len(hits)==1,(name,ending,hits)
        return hits.pop()
    tensors=load_file(adapter/'adapter_model.safetensors')
    updates={}
    for name in list(tensors):
        if not name.endswith('.lora_A.weight'): continue
        k=key(name.removesuffix('.lora_A.weight'),'.weight')
        assert k not in updates
        updates[k]=(tensors.pop(name),tensors.pop(name.replace('lora_A','lora_B')))
    assert not tensors and updates,list(tensors)[:8]
    biases={}
    if (adapter/'router_balancing_biases.pt').exists():
        for k,b in torch.load(adapter/'router_balancing_biases.pt',map_location='cpu',weights_only=True).items():
            slot=key(k,'.gate.e_score_correction_bias' if arch=='n' and k.endswith('.mixer') else '.e_score_correction_bias')
            assert slot not in biases and torch.isfinite(b).all()
            biases[slot]=b
        if arch=='n': assert set(biases)=={k for k in idx if k.startswith('backbone.layers.') and k.endswith('.gate.e_score_correction_bias')}
    print('FOLD',len(updates),'linear layers,',len(biases),'router updates',flush=True)
    target.mkdir()
    for f in base.iterdir():
        if not f.is_file(): continue
        if f.name not in set(idx[k] for k in [*updates,*biases]):
            (target/f.name).symlink_to(f)
            continue
        data=load_file(f)
        for k in list(data):
            if k in updates:
                a,b=updates.pop(k)
                delta=(b.cuda().float()@a.cuda().float())*scale
                assert delta.shape==data[k].shape and torch.isfinite(delta).all()
                data[k]=(data[k].cuda().float()+delta).to(data[k].dtype).cpu()
            elif k in biases:
                v=biases.pop(k)
                assert data[k].shape==v.shape
                data[k]=v.float().contiguous()
        save_file(data,target/f.name,metadata={'format':'pt'})
        del data
    assert not updates and not biases
    torch.cuda.empty_cache()
