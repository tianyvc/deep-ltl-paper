"""Bounded, predeclared baseline/hv_track pilot; does not certify paper gains."""
import argparse,concurrent.futures,hashlib,json,os,pathlib,signal,subprocess,sys,time,traceback

def dump(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)

def execute(command,log,timeout,environment):
    started=time.monotonic()
    with log.open('w') as stream:
        process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=environment,start_new_session=True)
        try:code=process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            raise TimeoutError('Hard time limit: '+str(command))
    if code:raise RuntimeError('Exit '+str(code)+': '+str(log))
    return time.monotonic()-started

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=pathlib.Path,required=True)
    p.add_argument('--devices',nargs='+',default=['0','1'],help='GPU indices or cpu, one worker per entry')
    p.add_argument('--steps',type=int,default=32768)
    p.add_argument('--train-seconds',type=int,default=360)
    p.add_argument('--eval-seconds',type=int,default=240)
    p.add_argument('--envs',nargs='+',choices=['PointLtl2-v0','LetterEnv-v0','FlatWorld-v0'],default=['PointLtl2-v0','LetterEnv-v0'])
    p.add_argument('--configurations',nargs='+',choices=['baseline','hv_only','msgnn_only','hv_track','msgnn_track','full_no_options'],default=['baseline','hv_track'])
    p.add_argument('--seeds',nargs='+',type=int,default=[1,2,3])
    p.add_argument('--episodes',type=int,default=10,help='Evaluation episodes per formula and training seed')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--num-procs',type=int,default=4)
    p.add_argument('--rollout-steps',type=int,default=512)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--skip-checks',action='store_true',help='Use when integration checks have already run')
    args=p.parse_args()
    if min(args.steps,args.episodes,args.num_procs,args.rollout_steps,args.epochs,args.batch_size,args.train_seconds,args.eval_seconds)<=0:
        p.error('Training and evaluation budgets must be positive')
    if args.steps%(args.num_procs*args.rollout_steps):
        p.error('--steps must be a multiple of --num-procs times --rollout-steps')
    if any(len(values)!=len(set(values)) for values in (args.envs,args.configurations,args.seeds)):
        p.error('Repeated experiments would write to the same output directory')
    args.output.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONPATH='src:src/envs/zones/safety-gymnasium',MUJOCO_GL='egl',PYTHONHASHSEED='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    inputs=sorted([*pathlib.Path('src').rglob('*.py'),pathlib.Path(__file__),pathlib.Path('scripts/evaluate_tlt.py'),pathlib.Path('configurations/paper_tasks.json'),pathlib.Path('rabinizer4/lib/owl.jar'),pathlib.Path('rabinizer4/bin/ltl2ldba')])
    plan=dict(created_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},settings=vars(args)|{'output':str(args.output)},evaluation_reset_seed=10001)
    dump(args.output/'plan.json',plan)
    if any(device!='cpu' for device in args.devices):
        (args.output/'gpu-before.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True))
    if not args.skip_checks:
        for name,command in [('transition',[sys.executable,'tests/test_curriculum_transition.py']),('contracts',[sys.executable,'tests/test_tlt_curriculum.py']),('mapping',[sys.executable,'tests/test_paper_mapping.py','--output',str(args.output/'mapping.json')]),('upstream',[sys.executable,'scripts/verify_tlt_upstream.py','--output',str(args.output/'upstream.json')])]:
            execute(command,args.output/(name+'.log'),180,env)

    def worker(jobs,physical):
        local=dict(env,CUDA_VISIBLE_DEVICES='' if physical=='cpu' else physical)
        device='cpu' if physical=='cpu' else 'cuda:0'
        rows=[]
        for environment,configuration,seed in jobs:
            slug=f'{environment}-{configuration}-s{seed}'
            run=args.output/slug
            state_path=args.output/(slug+'.state.json')
            row=dict(id=slug,configuration=configuration,environment=environment,seed=seed,worker=physical,state='running')
            try:
                train=[sys.executable,'src/train/train_tlt.py','--env',environment,'--configuration',configuration,'--output',str(run),'--steps',str(args.steps),'--seed',str(seed),'--device',device,'--num-procs',str(args.num_procs),'--rollout-steps',str(args.rollout_steps),'--epochs',str(args.epochs),'--batch-size',str(args.batch_size),'--threads','2','--max-seconds',str(args.train_seconds)]
                row['train_command']=train
                dump(state_path,row)
                row['train_seconds']=execute(train,args.output/(slug+'.train.log'),args.train_seconds+180,local)
                row['progress']=json.loads((run/'progress.json').read_text())
                config=json.loads((run/'config.json').read_text())
                if any(plan['source_sha256'].get(path)!=digest for path,digest in config['implementation_sha256'].items()):
                    raise RuntimeError('Training source changed after the experiment was planned')
                if row['progress']['steps']!=args.steps:
                    raise RuntimeError(f"Expected {args.steps} steps, got {row['progress']['steps']}")
                evaluate=[sys.executable,'scripts/evaluate_tlt.py','--checkpoint',str(run/'status.pth'),'--output',str(run/'evaluation'),'--episodes',str(args.episodes),'--seed',str(plan['evaluation_reset_seed']),'--device',device,'--max-seconds',str(args.eval_seconds)]
                row['eval_command']=evaluate
                dump(state_path,row)
                row['eval_seconds']=execute(evaluate,args.output/(slug+'.eval.log'),args.eval_seconds+120,local)
                row['evaluation']=json.loads((run/'evaluation/summary.json').read_text())
                if row['evaluation']['evaluator_sha256']!=plan['source_sha256']['scripts/evaluate_tlt.py']:
                    raise RuntimeError('Evaluation source changed after the experiment was planned')
                if row['evaluation']['completed_episodes']!=3*args.episodes:
                    raise RuntimeError('Evaluation budget incomplete')
                row['state']='completed'
            except Exception as exc:
                row.update(state='failed',error=repr(exc),traceback=traceback.format_exc())
            dump(state_path,row)
            rows.append(row)
            print(json.dumps({key:row[key] for key in ['id','state']}),flush=True)
        return rows
    rows=[]
    jobs=[(environment,configuration,seed) for environment in args.envs for seed in args.seeds for configuration in args.configurations]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        futures=[pool.submit(worker,jobs[index::len(args.devices)],physical) for index,physical in enumerate(args.devices)]
        for future in concurrent.futures.as_completed(futures):rows.extend(future.result())
    rows.sort(key=lambda r:r['id']);dump(args.output/'runs.json',rows)
    dump(args.output/'status.json',dict(state='completed' if all(r['state']=='completed' for r in rows) else 'failed',runs=len(rows),failures=sum(r['state']=='failed' for r in rows),finished_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    if any(row['state']!='completed' for row in rows):
        raise SystemExit(1)
if __name__=='__main__':main()
