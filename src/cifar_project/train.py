"""Frozen full 45k/5k training; never reads either test dataset."""
import argparse
import csv
import json
import math
import signal
import time

import torch
from torch.utils.data import DataLoader, RandomSampler

from . import augmentation, common, data, pilot, predict


def validate_config(config):
    """Require every scientific choice explicitly; no formal defaults."""
    required = {'kind', 'formal_run', 'model', 'policy', 'seed', 'epochs', 'max_steps',
                'batch_size', 'threads', 'device', 'optimizer', 'scheduler',
                'checkpoint_rule', 'precision', 'amp', 'tf32', 'paired_augmentation', 'normalization'}
    if not required <= config.keys():
        raise ValueError(f'missing explicit formal config fields: {sorted(required-config.keys())}')
    if config.keys()-required:
        raise ValueError(f'unknown formal config fields: {sorted(config.keys()-required)}')
    if config['kind'] != 'formal_train_validation' or config['formal_run'] is not True:
        raise ValueError('explicit formal_train_validation config required')
    if config['model'] not in ('small_cnn', 'resnet18') or config['policy'] not in ('baseline', 'color_jitter'):
        raise ValueError('unsupported model/policy')
    for key in ('epochs', 'max_steps', 'batch_size', 'threads'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if type(config['seed']) is not int or config['seed'] not in range(5):
        raise ValueError('seed must be 0..4')
    if config['max_steps'] != config['epochs'] * math.ceil(45000/config['batch_size']):
        raise ValueError('schedule must cover every full training epoch')
    if config['scheduler'] not in ({'name': 'none'}, {'name': 'linear_to_zero'}):
        raise ValueError('scheduler must be exactly {"name": "none"} or {"name": "linear_to_zero"}')
    if config['checkpoint_rule'] not in ('best_validation_accuracy_earliest', 'last_epoch'):
        raise ValueError('unsupported explicit checkpoint rule')
    if config['precision'] != 'float32' or config['amp'] is not False or config['tf32'] is not False:
        raise ValueError('only explicit float32, AMP off, TF32 off supported')
    opt = config['optimizer']
    if not isinstance(opt, dict) or opt.get('name') not in ('SGD', 'AdamW'):
        raise ValueError('explicit SGD or AdamW optimizer required')
    keys = {'name','learning_rate','weight_decay'} | ({'momentum'} if opt['name']=='SGD' else {'betas','eps'})
    if set(opt) != keys:
        raise ValueError('optimizer must specify all supported parameters explicitly')
    for key in keys-{'name','betas'}:
        value=opt[key]
        if type(value) not in (int,float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'invalid optimizer {key}')
    if opt['learning_rate'] <= 0 or (opt['name']=='SGD' and opt['momentum'] >= 1):
        raise ValueError('invalid learning rate/momentum')
    if opt['name']=='AdamW' and (not isinstance(opt['betas'],list) or len(opt['betas'])!=2 or any(type(x) not in (int,float) or not 0<=x<1 for x in opt['betas']) or opt['eps']<=0):
        raise ValueError('invalid AdamW betas/eps')
    if config['normalization'] != {'mean':[0.5]*3, 'std':[0.5]*3}:
        raise ValueError('unsupported normalization; explicitly use mean/std 0.5')
    augmentation.validate_spec(config['paired_augmentation'])
    common.resolve_device(config['device'])


def make_optimizer(model, config):
    opt=config['optimizer']
    kwargs=dict(lr=opt['learning_rate'],weight_decay=opt['weight_decay'])
    if opt['name']=='SGD':
        return torch.optim.SGD(model.parameters(),momentum=opt['momentum'],**kwargs)
    return torch.optim.AdamW(model.parameters(),betas=tuple(opt['betas']),eps=opt['eps'],**kwargs)


def verify_frozen_source(frozen):
    """Check the public release manifest in a clone or a downloaded archive."""
    integrity = json.loads((common.ROOT / "docs/training_integrity.json").read_text(encoding="utf-8"))
    if frozen != integrity["training_source_commit"]:
        raise ValueError("unknown frozen source commit")
    for relative, expected in integrity["sha256"].items():
        if common.file_hash(common.ROOT / relative) != expected:
            raise ValueError(f"release integrity mismatch: {relative}")


def frozen_inputs(run_id, manifest_path='configs/experiment_manifest.json', contract_path='configs/data_contract.json'):
    manifest=json.loads(common.root_path(manifest_path).read_text())
    contract=json.loads(common.root_path(contract_path).read_text())
    if manifest.get('freeze_status')!='approved' or contract.get('freeze_status')!='approved':
        raise ValueError('manifest and data contract must be approved before formal training')
    if 'D' not in contract.get('verified_by',[]):
        raise ValueError('D data verification required')
    if 'A' not in manifest.get('approved_by',[]) or not manifest.get('frozen_at'):
        raise ValueError('A approval and freeze time required')
    source=common.source_record()
    verify_frozen_source(manifest.get('frozen_commit'))
    runs=[row for row in manifest['runs'] if row['run_id']==run_id]
    if len(runs)!=1 or not runs[0].get('config_ref'):
        raise ValueError('unique frozen run/config_ref required')
    row=runs[0]
    config_path=common.root_path(row['config_ref']).resolve()
    if not config_path.is_relative_to(common.ROOT.resolve()):
        raise ValueError('config escapes project')
    config=json.loads(config_path.read_text())
    validate_config(config)
    if any(config[k]!=row[k] for k in ('model','policy','seed')):
        raise ValueError('config differs from manifest run')
    # The public release manifest binds the protocol and all run configurations.
    if row.get('config_sha256') and row['config_sha256']!=common.json_hash(config):
        raise ValueError('frozen config hash mismatch')
    return config, contract, source


def reserve_attempt(run_id, attempt):
    if type(attempt) is not int or attempt<1:
        raise ValueError('attempt must be positive')
    path=common.output_path(f'artifacts/formal/{run_id}/attempt-{attempt}/summary.json','formal').parent
    path.mkdir(parents=True,exist_ok=False)
    return path


def optimize(model, loader, validation_loader, device, config, run_id, loss_stream, trace):
    """Consume the complete schedule, selecting exclusively on validation."""
    optimizer=make_optimizer(model,config)
    augment=augmentation.PairedAugmentation(config['seed'],config['policy'],config['paired_augmentation'],trace)
    writer=csv.DictWriter(loss_stream,fieldnames=['step','epoch','loss','learning_rate']); writer.writeheader()
    lr0=config['optimizer']['learning_rate']; linear=config['scheduler']['name']=='linear_to_zero'
    initial=pilot.parameter_hash(model)
    steps=0; best=-1; selected=None; history=[]; selected_epoch=None
    for epoch in range(config['epochs']):
        started=time.perf_counter(); model.train()
        for images,labels,ids in loader:
            images=augment.batch(images,ids,epoch,steps+1)
            optimizer.zero_grad(set_to_none=True)
            logits=model(images.to(device))
            if logits.shape!=(len(labels),10) or not torch.isfinite(logits).all():
                raise ValueError('training logits must be finite Nx10')
            loss=torch.nn.functional.cross_entropy(logits,labels.to(device))
            if not torch.isfinite(loss): raise ValueError('nonfinite training loss')
            loss.backward()
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads): raise ValueError('nonfinite gradients')
            # Step k (k steps already completed) uses lr0*(1-k/max_steps): lr0 first, lr0/max_steps last.
            rate=lr0*(1-steps/config['max_steps']) if linear else lr0
            for group in optimizer.param_groups: group['lr']=rate
            optimizer.step(); steps+=1
            if not all(torch.isfinite(p).all() for p in model.parameters()): raise ValueError('nonfinite parameters')
            writer.writerow(dict(step=steps,epoch=epoch+1,loss=float(loss.detach().cpu()),learning_rate=rate))
        rows=predict.predict_rows(model,validation_loader,device,run_id)
        score=sum(r['true_label']==r['pred_label'] for r in rows)/len(rows)
        history.append(dict(epoch=epoch+1,validation_accuracy=score,steps=steps,epoch_seconds=time.perf_counter()-started))
        if config['checkpoint_rule']=='last_epoch' or score>best:
            best=score; selected_epoch=epoch+1
            selected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if steps!=config['max_steps'] or pilot.parameter_hash(model)==initial:
        raise ValueError('schedule mismatch or no parameter update')
    model.load_state_dict(selected)
    return dict(steps=steps,epochs_completed=config['epochs'],parameters_changed=True,
                finite_loss_gradients_parameters=True,initialization_sha256=initial), history, selected_epoch


def verify_data_contract(hashes, split_path, contract):
    if hashes != contract['cifar10_train']['files_sha256'] or common.file_hash(common.root_path(split_path)) != contract['split']['indices_sha256']:
        raise ValueError('frozen data/split hash mismatch')


def run(run_id, attempt, data_root='data/raw', manifest_path='configs/experiment_manifest.json', contract_path='configs/data_contract.json'):
    config,contract,source=frozen_inputs(run_id,manifest_path,contract_path)
    # Validate real data before reserving a potentially expensive attempt.
    images,labels,hashes=data.load_train(data_root)
    split_path=contract['split']['indices_ref']; split=data.read_split(split_path,labels)
    verify_data_contract(hashes,split_path,contract)
    if len(split['train_indices'])!=45000 or len(split['validation_indices'])!=5000:
        raise ValueError('formal training requires complete 45k/5k split')
    output=reserve_attempt(run_id,attempt); start=common.now(); clock=time.perf_counter()
    identity=dict(data_sha256=common.json_hash(hashes),source_files_sha256=hashes,
                  split_sha256=common.json_hash(split),split_file_sha256=contract['split'].get('indices_sha256'))
    common.write_json(output/'attempt.json',dict(kind='formal_train_validation_attempt',run_id=run_id,
                      attempt=attempt,config=config,config_sha256=common.json_hash(config),code=source,
                      started_at=start,command=common.command_record(),**identity),'formal')
    previous_handler=signal.getsignal(signal.SIGTERM)
    def terminate(signum, frame):
        raise InterruptedError('formal training interrupted by SIGTERM')
    try:
        signal.signal(signal.SIGTERM,terminate)
        torch.set_num_threads(config['threads']); common.seed_everything(config['seed'])
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision('highest'); device=common.resolve_device(config['device'])
        dataset=data.TrainSubset(images,labels,split['train_indices'],normalize=False)
        loader=DataLoader(dataset,batch_size=config['batch_size'],sampler=RandomSampler(dataset,generator=augmentation.generator(config['seed'],'shuffle')),generator=augmentation.generator(config['seed'],'loader'),num_workers=0)
        val_loader=DataLoader(data.TrainSubset(images,labels,split['validation_indices']),batch_size=config['batch_size'],shuffle=False)
        model=augmentation.initialized_model(config['model'],config['seed']).to(device)
        with (output/'batch_loss.csv').open('x',newline='') as losses, (output/'augmentation_trace.jsonl').open('x') as trace:
            checks,history,selected_epoch=optimize(model,loader,val_loader,device,config,run_id,losses,trace)
        checkpoint=dict(kind='formal_train_validation',model=config['model'],policy=config['policy'],run_id=run_id,config=config,environment=common.environment(device),split_sha256=common.json_hash(split),data_sha256=common.json_hash(hashes),validation_indices=split['validation_indices'],selected_epoch=selected_epoch,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()})
        with (output/'checkpoint.pt').open('xb') as stream: torch.save(checkpoint,stream)
        ids=[f'cifar10_train:{i}' for i in split['validation_indices']]
        rows=predict.validate_rows(predict.predict_rows(model,val_loader,device,run_id),ids,labels)
        restored,_=predict.load_checkpoint(output/'checkpoint.pt',device)
        reload_check=predict.compare_rows(predict.predict_rows(restored,val_loader,device,run_id),rows,ids,labels)
        common.write_csv(output/'validation_predictions.csv',rows,predict.COLUMNS,'formal')
        summary=dict(kind='formal_train_validation',formal_run=True,status='trained',test_evaluated=False,protocol_frozen=True,run_id=run_id,attempt=attempt,model=config['model'],config=config,config_sha256=common.json_hash(config),split_sha256=common.json_hash(split),data_sha256=common.json_hash(hashes),source_files_sha256=hashes,train_samples=45000,validation_samples=5000,train_indices_sha256=common.json_hash(split['train_indices']),validation_indices_sha256=common.json_hash(split['validation_indices']),training_checks=checks,validation_history=history,selected_epoch=selected_epoch,reload_check=reload_check,environment=common.environment(device),code=source,started_at=start,ended_at=common.now(),runtime_seconds=time.perf_counter()-clock,command=common.command_record())
        for name,key in [('checkpoint.pt','checkpoint_sha256'),('validation_predictions.csv','predictions_sha256'),('batch_loss.csv','batch_loss_sha256')]: summary[key]=common.file_hash(output/name)
        summary['pairing']=dict(version=augmentation.VERSION,stream_seeds={n:augmentation.stream_seed(config['seed'],n) for n in augmentation.STREAMS},coordinates='geometry/color keyed by epoch and original sample ID; zero-based epoch',trace_sha256=common.file_hash(output/'augmentation_trace.jsonl'),checkpoint_rule=config['checkpoint_rule'],optimizer=config['optimizer'],amp=False)
        common.write_json(output/'summary.json',summary,'formal'); return summary
    except BaseException as exc:
        common.write_json(output/'summary.json',dict(kind='formal_train_validation',formal_run=True,status='failed',test_evaluated=False,run_id=run_id,attempt=attempt,config=config,code=source,error=f'{type(exc).__name__}: {exc}',started_at=start,ended_at=common.now(),**identity),'formal')
        raise
    finally:
        signal.signal(signal.SIGTERM,previous_handler)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True); parser.add_argument('--attempt',type=int,required=True)
    parser.add_argument('--data-root',default='data/raw')
    args=parser.parse_args(argv)
    try:
        print(json.dumps(run(args.run_id,args.attempt,args.data_root),sort_keys=True)); return 0
    except (ValueError,OSError,RuntimeError,KeyError) as exc: parser.exit(1,f'Train failed: {exc}\n')


if __name__=='__main__': raise SystemExit(main())
