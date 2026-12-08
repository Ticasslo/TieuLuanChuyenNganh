# Bổ sung cho phiên Kaggle, không sửa mã notebook B3 đã chạy.
import hashlib
import importlib
import inspect
from pathlib import Path

SOURCES = ('era5l', 'eobs', 'mswep', 'gleam', 'q')
INSERT = '''        # Source ablation: fixed mask after loader augmentation, before embedding.
        experiment = self.cfg.experiment_name
        if experiment.startswith('ABL_without_'):
            source = experiment.split('_')[2]
            if source not in ('era5l', 'eobs', 'mswep', 'gleam', 'q'):
                raise ValueError('Unknown ablation source: ' + source)
            groups = self.cfg.hindcast_inputs
            index = ('era5l', 'eobs', 'mswep', 'gleam', 'q').index(source)
            if list(map(len, groups)) != [21, 7, 1, 2, 2]:
                raise ValueError('Ablation requires the verified five B3 source groups')
            hidden = dict(data['x_d_hindcast'])
            for name in groups[index]:
                hidden[name] = torch.full_like(hidden[name], torch.nan)
            data = dict(data, x_d_hindcast=hidden)
'''

def install_ablation():
    module = importlib.import_module('neuralhydrology.modelzoo.sequential_forecast_lstm')
    path = Path(inspect.getfile(module))
    original = path.read_text(encoding='utf-8')
    anchor = '        x_h = self.hindcast_embedding_net(data)'
    if original.count(anchor) != 1 or 'Source ablation: fixed mask' in original:
        raise RuntimeError('Unexpected source or patch already installed')
    modified = original.replace(anchor, INSERT + anchor)
    compile(modified, str(path), 'exec')
    old_class = module.SequentialForecastLSTM
    original_forward = old_class.forward
    path.write_text(modified, encoding='utf-8')
    exec(compile(modified, str(path), 'exec'), module.__dict__)
    old_class.forward = module.SequentialForecastLSTM.forward
    old_class._ablation_original_forward = original_forward
    # Preserve class identity for explicit super(SequentialForecastLSTM, self).
    module.SequentialForecastLSTM = old_class
    return {'file': path.name, 'original_sha256': hashlib.sha256(original.encode()).hexdigest(),
            'patched_sha256': hashlib.sha256(modified.encode()).hexdigest()}

def check_ablation(cfg):
    import copy
    import torch
    from neuralhydrology.modelzoo import get_model
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required for ablation preflight')
    cfg = copy.deepcopy(cfg)
    cfg.update_config({'device':'cuda:0', 'experiment_name':'ABL_full_seed111'})
    model = get_model(cfg).cuda().eval()
    groups = cfg.hindcast_inputs
    assert list(map(len, groups)) == [21,7,1,2,2]
    batch = {'x_d_hindcast':{n:torch.randn(2,364,1,device='cuda') for g in groups for n in g},
             'x_d_forecast':{n:torch.randn(2,1,1,device='cuda') for g in cfg.forecast_inputs for n in g},
             'x_s':torch.randn(2,len(cfg.static_attributes),device='cuda')}
    before = {k:{n:v.clone() for n,v in value.items()} if isinstance(value,dict) else value.clone()
              for k,value in batch.items()}
    reference=model._ablation_original_forward(batch)['y_hat']
    torch.testing.assert_close(reference,model(batch)['y_hat'],rtol=0,atol=0)
    # Check masked mean against a direct mean of the remaining embeddings.
    embedding=model.hindcast_embedding_net
    for removed in range(5):
        xd=dict(batch['x_d_hindcast'])
        for name in groups[removed]:
            xd[name]=torch.full_like(xd[name],torch.nan)
        vectors=[]
        for j,group in enumerate(groups):
            if j!=removed:
                raw=torch.cat([xd[n] for n in group],dim=-1).transpose(0,1)
                vectors.append(embedding.dynamics_embeddings[j](raw))
        torch.testing.assert_close(embedding._masked_mean_embedding(xd),torch.stack(vectors).mean(0),rtol=1e-6,atol=1e-6)
    empty={n:torch.full_like(v,torch.nan) for n,v in batch['x_d_hindcast'].items()}
    assert torch.count_nonzero(embedding._masked_mean_embedding(empty))==0
    rows=[]
    for index,source in enumerate(SOURCES):
        cfg.update_config({'experiment_name':f'ABL_without_{source}_seed111'})
        captured=[]
        hook=model.hindcast_embedding_net.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
        rng=torch.cuda.get_rng_state().clone()
        output=model(batch)['y_hat']
        assert torch.equal(rng,torch.cuda.get_rng_state()), 'Mask consumed RNG in eval'
        hook.remove()
        assert torch.isfinite(output).all()
        seen=captured[-1]
        for j,g in enumerate(groups):
            for name in g:
                if j==index:
                    assert seen['x_d_hindcast'][name].isnan().all()
                else:
                    torch.testing.assert_close(seen['x_d_hindcast'][name],batch['x_d_hindcast'][name],rtol=0,atol=0)
        assert seen['x_d_forecast'] is batch['x_d_forecast'] and seen['x_s'] is batch['x_s']
        changed=dict(batch,x_d_hindcast=dict(batch['x_d_hindcast']))
        for name in groups[index]:
            changed['x_d_hindcast'][name]=torch.full_like(changed['x_d_hindcast'][name],9876)
        torch.testing.assert_close(output,model(changed)['y_hat'],rtol=0,atol=0)
        model.zero_grad(set_to_none=True)
        model.train()
        training_output=model(batch)['y_hat']
        assert torch.isfinite(training_output).all()
        training_output[:,-1:].square().mean().backward()
        model.eval()
        assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
        assert all(p.grad is None or torch.count_nonzero(p.grad)==0
                   for p in model.hindcast_embedding_net.dynamics_embeddings[index].parameters())
        # A new instance follows the persisted experiment name after loading weights.
        restored=get_model(cfg).cuda().eval()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(output,restored(batch)['y_hat'],rtol=0,atol=0)
        del restored
        rows.append({'source':source,'masked_only_selected_group':True,'forecast_static_unchanged':True,
                     'value_invariance':True,'finite_forward_backward':True,'reload':True,'eval_rng_unchanged':True,
                     'full_unchanged':True,'masked_mean_direct_check':True,'all_missing_zero':True})
    for key,value in before.items():
        if isinstance(value,dict):
            for name,tensor in value.items():
                torch.testing.assert_close(batch[key][name],tensor,rtol=0,atol=0)
        else:
            torch.testing.assert_close(batch[key],value,rtol=0,atol=0)
    del model
    torch.cuda.empty_cache()
    return rows
