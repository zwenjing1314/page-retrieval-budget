import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
out=Path(sys.argv[1]).resolve(); out.mkdir(parents=True,exist_ok=False)
config=f'''config:
  (): colpali_engine.trainer.colmodel_training.ColModelTrainingConfig
  output_dir: {str(out/'adapter').replace(chr(92),'/')}
  model:
    (): tiny_fixture.make_model
  processor:
    (): tiny_fixture.TinyProcessor
  dataset_loading_func: !ext tiny_fixture.make_dataset
  loss_func:
    (): colpali_engine.loss.late_interaction_losses.ColbertPairwiseCELoss
  peft_config:
    (): peft.LoraConfig
    r: 4
    lora_alpha: 4
    lora_dropout: 0.0
    target_modules: '(.*language_model.*(q_proj|v_proj).*$|.*custom_text_proj.*$)'
  tr_args:
    (): transformers.TrainingArguments
    output_dir: {str(out/'trainer').replace(chr(92),'/')}
    max_steps: 2
    per_device_train_batch_size: 2
    learning_rate: 0.00005
    save_strategy: 'no'
    eval_strategy: 'no'
    logging_steps: 1
    report_to: 'none'
    use_cpu: true
    dataloader_num_workers: 0
    disable_tqdm: true
'''
(out/'config.yaml').write_text(config,encoding='utf-8')
env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(ROOT/'training/upstream/colpali'),str(ROOT/'training/src')])
env['HF_HUB_OFFLINE']='1'
command=[sys.executable,str(ROOT/'training/upstream/colpali/scripts/train/train_colbert.py'),str(out/'config.yaml')]
start=time.perf_counter()
with (out/'console.log').open('w',encoding='utf-8') as log:
    result=subprocess.run(command,cwd=ROOT/'training/upstream/colpali',env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180)
report=dict(command=command,exit_code=result.returncode,seconds=time.perf_counter()-start,
    adapter_saved=(out/'adapter/adapter_model.safetensors').exists(),synthetic_fixture=True,
    original_cli_unmodified=True,full_model_acceptance=False)
(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2));print((out/'console.log').read_text(encoding='utf-8')[-4500:])
if result.returncode or not report['adapter_saved']:sys.exit(1)
