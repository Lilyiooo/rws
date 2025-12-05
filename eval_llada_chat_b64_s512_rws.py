from mmengine.config import read_base
from opencompass.runners import LocalRunner
from opencompass.partitioners import NaivePartitioner, NumWorkerPartitioner, SizePartitioner
from opencompass.tasks import OpenICLInferTask, OpenICLEvalTask
from opencompass.models import LLaDACausalLM_rws

with read_base():
    from opencompass.configs.datasets.gsm8k.gsm8k_gen_17d0dc import gsm8k_datasets  # noqa: F401, F403
    from opencompass.configs.datasets.mmlu.mmlu_gen import mmlu_datasets
    from opencompass.configs.datasets.mmlu_pro.mmlu_pro_gen import mmlu_pro_datasets
    from opencompass.configs.datasets.gpqa.gpqa_gen import gpqa_datasets
    from opencompass.configs.datasets.math.math_500_gen import math_datasets
    # from opencompass.configs.datasets.bbh.bbh_gen import bbh_datasets
    # from opencompass.configs.datasets.mbpp.mbpp_gen_830460_maxoutlen_256 import mbpp_datasets
    from opencompass.configs.datasets.mbpp.mbpp_gen_hsy import mbpp_datasets as mbpp_datasets_hsy
    # from opencompass.configs.datasets.mbpp.mbpp_gen_wqq import mbpp_datasets as mbpp_datasets_wqq
    from opencompass.configs.datasets.humaneval.humaneval_gen_chat import humaneval_datasets
    from opencompass.configs.datasets.piqa.piqa_gen import piqa_datasets

    # from opencompass.configs.datasets.ARC_e.ARC_e_ppl_a450bd import ARC_e_datasets
    # from opencompass.configs.datasets.ARC_c.ARC_c_ppl_a450bd import ARC_c_datasets


datasets = []
# datasets += gsm8k_datasets
# datasets += mmlu_datasets
# datasets += mmlu_pro_datasets
# datasets += gpqa_datasets
# datasets += math_datasets
# datasets += bbh_datasets
# datasets += mbpp_datasets
# datasets += mbpp_datasets_hsy
# datasets += mbpp_datasets_wqq
datasets += humaneval_datasets
# datasets += piqa_datasets
max_seq_len = 2048
max_out_len = 256

num_gpus = {
    'llama_3_8b_base': 1, 'llama_3_8b_chat': 1,

    'llada_8b_base': 1, 'llada_8b_chat': 1, 'llada_1_5_8b': 1, 

    'dream_v0_7b_base': 1, 'dream_v0_7b_chat': 1, 
}

path_dict = {
    # 'llama_3_8b_base': '/inspire/hdd/ws-8207e9e2-e733-4eec-a475-cfa1c36480ba/embodied-multimodality/public/downloaded_ckpts/Meta-Llama-3-8B',
    # 'llama_3_8b_chat': '/inspire/hdd/ws-8207e9e2-e733-4eec-a475-cfa1c36480ba/embodied-multimodality/public/downloaded_ckpts/Meta-Llama-3-8B-Instruct/',

    'llada_8b_base': '/inspire/hdd/ws-8207e9e2-e733-4eec-a475-cfa1c36480ba/embodied-multimodality/public/downloaded_ckpts/LLaDA-8B-Base/', 
    'llada_8b_chat': '/inspire/hdd/ws-8207e9e2-e733-4eec-a475-cfa1c36480ba/embodied-multimodality/public/downloaded_ckpts/LLaDA-8B-Instruct/', 
    
    'llada_1_5_8b': '/inspire/hdd/ws-8207e9e2-e733-4eec-a475-cfa1c36480ba/embodied-multimodality/public/downloaded_ckpts/LLaDA-1.5/', 

    'dream_v0_7b_chat': '/inspire/hdd/ws-8207e9e2-e733-4eec-a475-cfa1c36480ba/embodied-multimodality/public/downloaded_ckpts/Dream-v0-Instruct-7B/', 
    'dream_v0_7b_base': '/inspire/hdd/ws-8207e9e2-e733-4eec-a475-cfa1c36480ba/embodied-multimodality/public/downloaded_ckpts/Dream-v0-Base-7B/', 
}

# RWS Configuration
RM_STATS = {
    "Skywork": {"mu": -4.95,  "sigma": 11.18},
    "LlamaOB": {"mu": -3.57,  "sigma": 2.69},
    "Intern":  {"mu": 0.95,   "sigma": 1.32},
    "Eurus":   {"mu": 954.75, "sigma": 1697.11},
    "GRM":     {"mu": -2.99,  "sigma": 3.84},
    "QRM":     {"mu": 0.78,   "sigma": 0.14},
}

# Select RM
rm_name = "Skywork"
rm_path = "/inspire/hdd/project/embodied-multimodality/liuxiaoran-240108120089/projects_402/models/ Skywork-Reward-Llama-3.1-8B"
# rm_path = "Skywork/Skywork-Reward-Llama-3.1-8B" # Fallback or HF path

rws_config = {
    "enable": True,
    "model_path": rm_path,
    "mu_R": RM_STATS[rm_name]["mu"],
    "sigma_R": RM_STATS[rm_name]["sigma"],
    "s_R": 2.0, # Strength
    "epsilon": 1e-5,
    "torch_dtype": "bfloat16"
}

models = [
    # ('llada_8b_base-wr128_b64_s512', {}, {'steps': 512, 'block_length': 64, }, 128),
    # ('llada_8b_base-b64_s512_wr256', {}, {'steps': 512, 'block_length': 64, }, 256),
    ('llada_8b_base-wr256_b64_s256_rws', {}, {'steps': 256, 'block_length': 64, }, 256),
    # ('llada_8b_base-wr1024_b64_s512', {}, {'steps': 512, 'block_length': 64, }, 1024),
    # ('llada_1_5_8b-b64_s512-bf16', {}, {'steps': 512, 'block_length': 64, }, None),
]

models = [
    dict(
        type=LLaDACausalLM_rws, abbr=abbr, path=path_dict[abbr.split('-')[0]], local_window_size = local_window_size,
        scaling_config=scaling_config, diffusion_config=diffusion_config, seed=2025, model_type=abbr.split('_')[0],
        model_kwargs={'flash_attention': True}, max_seq_len = max_seq_len, max_out_len=max_out_len, batch_size=1, 
        run_cfg=dict(num_gpus=num_gpus[abbr.split('-')[0]], num_procs=num_gpus[abbr.split('-')[0]]),
        # Add RWS Config here
        rws_config=rws_config
    ) for abbr, scaling_config, diffusion_config, local_window_size in models
]

work_dir = './outputs_rws/llada_8b_chat/'
# work_dir = './outputs/llada_local_window/'

# infer = dict(
#     partitioner=dict(type=NaivePartitioner), 
#     runner=dict(
#         type=LocalRunner,
#         task=dict(type=OpenICLInferTask), 
#     ),
# )

# eval = dict(
#     partitioner=dict(type=NaivePartitioner),
#     runner=dict(
#         type=LocalRunner,
#         max_num_workers=32, 
#         task=dict(type=OpenICLEvalTask, dump_details=True),
#     ),
# )
infer = dict(
    partitioner=dict(type=SizePartitioner, max_task_size=40, gen_task_coef=4),
    runner=dict(
        type=LocalRunner,
        # max_num_workers=2, retry=2, 
        task=dict(type=OpenICLInferTask),
    ),
)

eval = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(
        type=LocalRunner,
        max_num_workers=16, retry=2, 
        task=dict(type=OpenICLEvalTask, dump_details=True),
    ),
)

# python run.py eval/eval_llada_ruler.py --dump-eval-details -r
# python run.py eval/eval_llada_ruler.py --dump-eval-details -r --debug
