## copy from https://github.com/ML-GSAI/LLaDA/blob/main/generate.py

import torch
import numpy as np
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

def get_reward_score(reward_model, tokenizer, texts, device):
    """
    计算 Reward Score
    """
    # 简单的批处理处理
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
    with torch.no_grad():
        outputs = reward_model(**inputs)
        # 假设 Reward Model 输出 logits 的第一个值是分数 (如 Skywork, Eurus 等常见 RM)
        # 具体取决于模型结构，这里适配大多数 AutoModelForSequenceClassification
        scores = outputs.logits.squeeze(-1).float()
    return scores

def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens

from typing import Optional
@ torch.no_grad()
def generate(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336,
             # RWS Args
             reward_model=None, reward_tokenizer=None, model_tokenizer=None,
             mu_R=0.0, sigma_R=1.0, s_R=1.0, epsilon=1e-5):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The toke id of [MASK] is 126336.
        reward_model: HuggingFace Reward Model.
        reward_tokenizer: Tokenizer for Reward Model.
        model_tokenizer: Tokenizer for the Gen Model (to decode drafts).
        mu_R: Mean of rewards for normalization.
        sigma_R: Std of rewards for normalization.
        s_R: Reward scale factor.
    '''
    # print(steps, block_length)
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits

            # ================= RWS Logic Start =================
            if reward_model is not None and reward_tokenizer is not None and model_tokenizer is not None:
                # 1. Drafting: 构造潜在全序列
                current_prediction = torch.argmax(logits, dim=-1) # [B, L]
                draft_x = x.clone()
                # 将 MASK 位置填入当前预测的最优 Token
                # 注意：由于是 batch 操作，这里假设 batch=1，或者 mask_index 匹配
                # mask_index shape: [1, Total_Len]
                draft_x[mask_index] = current_prediction[mask_index]
                
                # 2. Scoring: 解码并打分
                # Decode draft sequence to text
                draft_texts = model_tokenizer.batch_decode(draft_x, skip_special_tokens=True)
                # print(f"draft_texts[0]:{draft_texts[0]:}")
                
                # Call Reward Model
                # scores: [B] (Scalar)
                r_raw = get_reward_score(reward_model, reward_tokenizer, draft_texts, model.device)
                
                # 3. Normalization & Scaling
                # r_norm = (r - mu) / sigma
                r_norm = (r_raw - mu_R) / sigma_R
                
                # Scale Factor: s_R * sqrt(sigmoid(r_norm) + epsilon)
                sigmoid_r = torch.sigmoid(r_norm)
                scale_factor = s_R * torch.sqrt(sigmoid_r + epsilon)
                
                # Apply scaling to logits
                # Expand scale_factor to match logits shape [B, L, V]
                # scale_factor is [B], make it [B, 1, 1]
                scale_factor = scale_factor.view(-1, 1, 1)
                
                logits = logits * scale_factor
                
                # Debug print (Optional, can be removed)
                # if i % 10 == 0:
                #     print(f"Step {i}: Reward={r_raw.item():.4f}, Scale={scale_factor.item():.4f}")
            # ================= RWS Logic End =================

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)

            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

    # return x[:, prompt.shape[1]:]
    return x


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Gen Model Path
    path = 'GSAI-ML/LLaDA-8B-Instruct'
    path = '/inspire/hdd/ws-8207e9e2-e733-4eec-a475-cfa1c36480ba/embodied-multimodality/public/downloaded_ckpts/LLaDA-8B-Instruct/'

    print(f"Loading Gen Model from {path}...")
    model = AutoModel.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    # Reward Model Statistics from paper
    # Format: {Key: {"mu": Mean, "sigma": Std}}
    RM_STATS = {
        "Skywork": {"mu": -4.95,  "sigma": 11.18},
        "LlamaOB": {"mu": -3.57,  "sigma": 2.69},
        "Intern":  {"mu": 0.95,   "sigma": 1.32},
        "Eurus":   {"mu": 954.75, "sigma": 1697.11},
        "GRM":     {"mu": -2.99,  "sigma": 3.84},
        "QRM":     {"mu": 0.78,   "sigma": 0.14},
    }

    # Reward Model Path (Using Skywork as requested example)
    rm_path = "/inspire/hdd/project/embodied-multimodality/liuxiaoran-240108120089/projects_402/models/Skywork-Reward-Llama-3.1-8B"
    rm_name = "Skywork" # Identify which config to use
    
    print(f"Loading Reward Model from {rm_path}...")
    
    # Load RM
    try:
        reward_tokenizer = AutoTokenizer.from_pretrained(rm_path)
        reward_model = AutoModelForSequenceClassification.from_pretrained(
            rm_path, 
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True
        ).eval()
    except Exception as e:
        print(f"Failed to load Reward Model: {e}")
        print("Continuing without RWS...")
        reward_model = None
        reward_tokenizer = None

    # prompt = "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?"
    # prompt = "You are an expert Python programmer, and here is your task: Write a function to find the similar elements from the given two tuple lists. Your code should pass these tests:\n\n assert similar_elements((3, 4, 5, 6),(5, 7, 4, 10)) == (4, 5)\nassert similar_elements((1, 2, 3, 4),(5, 4, 3, 7)) == (3, 4) \nassert similar_elements((11, 12, 14, 13),(17, 15, 14, 13)) == (13, 14) \n\n[BEGIN]\n 'def similar_elements(test_tup1, test_tup2):\r\n  res = tuple(set(test_tup1) & set(test_tup2))\r\n  return (res)' \n[DONE] \n\n \nYou are an expert Python programmer, and here is your task: Write a python function to identify non-prime numbers. Your code should pass these tests:\n\n assert is_not_prime(2) == False \nassert is_not_prime(10) == True \nassert is_not_prime(35) == True \n\n[BEGIN]\n 'import math\r\ndef is_not_prime(n):\r\n    result = False\r\n    for i in range(2,int(math.sqrt(n)) + 1):\r\n        if n % i == 0:\r\n            result = True\r\n    return result' \n[DONE] \n\n \nYou are an expert Python programmer, and here is your task: Write a function to find the largest integers from a given list of numbers using heap queue algorithm. Your code should pass these tests:\n\n assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],3)==[85, 75, 65] \nassert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],2)==[85, 75] \nassert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],5)==[85, 75, 65, 58, 35] \n\n[BEGIN]\n 'import heapq as hq\r\ndef heap_queue_largest(nums,n):\r\n  largest_nums = hq.nlargest(n, nums)\r\n  return largest_nums' \n[DONE] \n\n \nYou are an expert Python programmer, and here is your task: Write a python function to find the volume of a triangular prism. Your code should pass these tests:\n\n assert find_Volume(10,8,6) == 240\nassert find_Volume(3,2,2) == 6\nassert find_Volume(1,2,1) == 1  \n\n[BEGIN]\n"
    prompt = "from typing import List\n\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    \"\"\" Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n    False\n    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n    True\n    \"\"\"\n"

    # Add special tokens for the Instruct model. The Base model does not require the following two lines.
    m = [{"role": "user", "content": prompt}, ]
    prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)

    input_ids = tokenizer(prompt)['input_ids']
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)

    print("Generating...")
    
    # Get stats for current RM
    current_stats = RM_STATS.get(rm_name, {"mu": 0.0, "sigma": 1.0})
    print(f"Using RWS stats for {rm_name}: mu={current_stats['mu']}, sigma={current_stats['sigma']}")

    # RWS Parameters
    rws_params = {
        "reward_model": reward_model,
        "reward_tokenizer": reward_tokenizer,
        "model_tokenizer": tokenizer, # Pass Gen Model Tokenizer for drafting decode
        "mu_R": current_stats['mu'],
        "sigma_R": current_stats['sigma'],
        "s_R": 2.0,    # Strong scaling
        "epsilon": 1e-5
    }

    out = generate(
        model, 
        input_ids, 
        steps=256, 
        gen_length=256, 
        block_length=64, 
        temperature=0., 
        cfg_scale=0., 
        remasking='low_confidence',
        **rws_params
    )
    
    print("Output:")
    print(tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)[0])


if __name__ == '__main__':
    main()
