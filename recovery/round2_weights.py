"""Recover trained tensors from a pinned public GR00T base and changed tensors."""
import json
from contextlib import ExitStack
from pathlib import Path

def readers(root,stack):
    from safetensors import safe_open
    base=root/'training/models/GR00T-N1.7-3B'
    mapping={}
    for path in sorted(base.glob('*.safetensors')):
        file=stack.enter_context(safe_open(path,framework='pt',device='cpu'))
        mapping.update((k,file) for k in file.keys())
    assert mapping
    return mapping

def pack(root,run,stage):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    folder=stage/'training/weight_updates'/run.parent.name
    folder.mkdir(parents=True,exist_ok=True)
    recipe={}
    with ExitStack() as stack:
        base=readers(root,stack)
        for path in sorted(run.glob('*.safetensors')):
            changed={}
            with safe_open(path,framework='pt',device='cpu') as f:
                copy={}
                for key in f.keys():
                    value=f.get_tensor(key)
                    if key in base and torch.equal(value,base[key].get_tensor(key).to(value.dtype)):
                        copy[key]=str(value.dtype).split('.')[-1]
                    else:changed[key]=value
                recipe[path.name]=dict(copy=copy,metadata=f.metadata(),changed=bool(changed))
                if changed:
                    dest=folder/path.name
                    save_file(changed,str(dest))
                    yield dest
    dest=folder/'recipe.json'
    dest.write_text(json.dumps(recipe))
    yield dest

def unpack(root):
    import torch
    from safetensors.torch import load_file,save_file
    for recipe in (root/'training/weight_updates').glob('*/recipe.json'):
        target=root/'training/runs'/recipe.parent.name/'checkpoint-500'
        target.mkdir(parents=True,exist_ok=True)
        with ExitStack() as stack:
            base=readers(root,stack)
            for name,row in json.loads(recipe.read_text()).items():
                values=load_file(str(recipe.parent/name)) if row['changed'] else {}
                values.update({k:base[k].get_tensor(k).to(getattr(torch,dtype)).contiguous() for k,dtype in row['copy'].items()})
                save_file(values,str(target/name),metadata=row['metadata'])
