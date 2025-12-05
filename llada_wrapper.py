from typing import Dict, List, Optional, Union

import torch
from mmengine.device import is_npu_available

from opencompass.models.base import BaseModel, LMTemplateParser
from opencompass.models.base_api import APITemplateParser
from opencompass.registry import MODELS
from opencompass.utils.logging import get_logger
from opencompass.utils.prompt import PromptList

from ..huggingface_above_v4_33 import HuggingFaceBaseModel

from transformers import  AutoConfig
from transformers.generation.utils import GenerationConfig

from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
from .llada_generate import generate

import os
import random

import numpy as np


def _get_stopping_criteria(stop_words, tokenizer, batch_size):
    from transformers import StoppingCriteria, StoppingCriteriaList

    class MultiTokenEOSCriteria(StoppingCriteria):
        """Criteria to stop on the specified multi-token sequence."""

        def __init__(self, stop_words: List[str], tokenizer, batch_size: int):
            self.done_tracker = [False] * batch_size
            self.stop_words, self.max_sequence_id_len = [], 0
            for s in stop_words:
                self.stop_words.append(s)
                sequence_ids = tokenizer.encode(s, add_special_tokens=False)
                self.max_sequence_id_len = max(self.max_sequence_id_len, len(sequence_ids))
            self.tokenizer = tokenizer

        def __call__(self, input_ids, scores, **kwargs) -> bool:
            # compare the last len(stop) tokens
            lookback_ids_batch = input_ids[:, -self.max_sequence_id_len:]
            lookback_tokens_batch = self.tokenizer.batch_decode(lookback_ids_batch)
            for i, done in enumerate(self.done_tracker):
                if done:
                    continue
                self.done_tracker[i] = any(s in lookback_tokens_batch[i] for s in self.stop_words)
            return False not in self.done_tracker

    c = MultiTokenEOSCriteria(stop_words, tokenizer, batch_size)
    return StoppingCriteriaList([c])


def _get_possible_max_seq_len(max_seq_len, path):
    if max_seq_len is not None:
        return max_seq_len

    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    possible_keys = [
        'max_position_embeddings',
        'seq_length',
        'model_max_length', 
        'max_sequence_length', 
    ]
    for k in possible_keys:
        if hasattr(config, k):
            return getattr(config, k)
    raise ValueError('max_seq_len is not provided and cannot be inferred from the model config.')


def  _convert_base_messages(inputs):
    outputs = []
    for _input in inputs:
        if isinstance(_input, str):
            outputs.append(_input)
        else:
            messages = []
            for item in _input:
                messages.append(item['prompt'])
            outputs.append(''.join(messages))
    return outputs


def _set_model_kwargs_torch_dtype(model_kwargs):
    import torch
    if 'torch_dtype' not in model_kwargs:
        torch_dtype = torch.float16
    else:
        torch_dtype = {
            'torch.float16': torch.float16,
            'torch.bfloat16': torch.bfloat16,
            'torch.float': torch.float,
            'auto': 'auto',
            'None': None,
        }.get(model_kwargs['torch_dtype'])
    if torch_dtype is not None:
        model_kwargs['torch_dtype'] = torch_dtype
    return model_kwargs


@MODELS.register_module()
class LLaDACausalLM_rws(HuggingFaceBaseModel):

    def __init__(self,
                 path: str,
                 model_kwargs: dict = dict(),
                 tokenizer_path: Optional[str] = None,
                 tokenizer_kwargs: dict = dict(),
                 peft_path: Optional[str] = None,
                 peft_kwargs: dict = dict(),
                 tokenizer_only: bool = False,
                 generation_kwargs: dict = dict(),
                 max_seq_len: Optional[int] = None,
                 pad_token_id: Optional[int] = None,
                 stop_words: Optional[str] = [],
                 drop_middle: bool = False,

                 scaling_config: dict = None, 
                 diffusion_config: dict = None, 
                 model_type: str = None, 
                 seed: int = None, 
                 
                 # RWS Config
                 rws_config: dict = None,

                 **other_kwargs):

        if seed is not None:
            os.environ['PYTHONHASHSEED'] = str(seed) 
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False # if benchmark=True, deterministic will be False
            torch.backends.cudnn.deterministic = True # choose a deterministic algorithm 

        self.logger = get_logger()
        self.path = path
        self.tokenizer_only = tokenizer_only
        self.template_parser = LMTemplateParser()
        self.max_seq_len = max_seq_len  # _get_possible_max_seq_len(max_seq_len, path)
        self.drop_middle = drop_middle
        self._load_tokenizer(tokenizer_path or path, tokenizer_kwargs, pad_token_id)

        self.scaling_config = scaling_config

        if model_type == 'dream':
            self.diffusion_config = {'steps': 256, 'alg': 'entropy', 'return_dict_in_generate': True, }
        else:
            self.diffusion_config = {'steps': 128, 'block_length': 32, 'temperature': 0., 'cfg_scale': 0., 'remasking': 'low_confidence', }
        if diffusion_config is not None:
            self.diffusion_config.update(diffusion_config)

        print(self.diffusion_config, flush=True)
        
        # ================= RWS Initialization =================
        self.rws_config = rws_config or {}
        self.reward_model = None
        self.reward_tokenizer = None
        
        if self.rws_config.get('enable', False):
            rm_path = self.rws_config.get('model_path')
            print(f"Initializing RWS with Reward Model: {rm_path}", flush=True)
            try:
                # Load Reward Tokenizer
                self.reward_tokenizer = AutoTokenizer.from_pretrained(rm_path)
                
                # Load Reward Model
                # Check for specific dtype in config, default to bfloat16
                rm_dtype = self.rws_config.get('torch_dtype', torch.bfloat16)
                if isinstance(rm_dtype, str):
                     rm_dtype = getattr(torch, rm_dtype) if hasattr(torch, rm_dtype) else torch.float16

                self.reward_model = AutoModelForSequenceClassification.from_pretrained(
                    rm_path, 
                    torch_dtype=rm_dtype,
                    device_map='auto', # Let accelerate handle device placement
                    trust_remote_code=True
                ).eval()
                print("Reward Model loaded successfully.", flush=True)
            except Exception as e:
                self.logger.error(f"Failed to load Reward Model: {e}")
                print(f"Failed to load Reward Model: {e}. RWS will be DISABLED.", flush=True)
                self.reward_model = None
                self.reward_tokenizer = None
        # ======================================================

        self.model_type = model_type

        if not tokenizer_only:
            self._load_model(path=path, kwargs=model_kwargs, peft_path=peft_path, peft_kwargs=peft_kwargs)
        self.generation_kwargs = generation_kwargs
        self.stop_words = stop_words

        for k, v in other_kwargs.items():
            if v is not None:
                self.logger.warning(f'Unused argument {k}={v}')
    

    def _load_model(self, path: str, kwargs: dict, peft_path: Optional[str] = None, peft_kwargs: dict = dict()):
        from transformers import AutoModel, AutoModelForCausalLM

        DEFAULT_MODEL_KWARGS = dict(device_map='auto', trust_remote_code=True)
        model_kwargs = DEFAULT_MODEL_KWARGS
        model_kwargs.update(kwargs)
        model_kwargs = _set_model_kwargs_torch_dtype(model_kwargs)
        self.logger.debug(f'using model_kwargs: {model_kwargs}')
        if is_npu_available():
            model_kwargs['device_map'] = 'npu'

        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        # config.flash_attention = True

        if self.scaling_config is not None:
            scaling_factor = self.scaling_config['scaling_factor'] if 'scaling_factor' in self.scaling_config else 1
            config.rope_theta = config.rope_theta * scaling_factor
            print(f'{config.rope_theta=}', flush=True)

        if self.model_type == 'llama':
            self.model = AutoModelForCausalLM.from_pretrained(path, config=config, device_map='auto', 
                                                        torch_dtype=torch.bfloat16, trust_remote_code=True)
        elif self.model_type == 'dream':
            self.model = AutoModel.from_pretrained(path, config=config, device_map='auto', 
                                                   torch_dtype=torch.bfloat16, trust_remote_code=True)
        else:        
            ## 修改一下代码路径
            from .modeling_llada import LLaDAModelLM
            self.model = LLaDAModelLM.from_pretrained(path, config=config, device_map='auto', 
                                                        torch_dtype=torch.bfloat16, trust_remote_code=True)

        if peft_path is not None:
            from peft import PeftModel
            peft_kwargs['is_trainable'] = False
            self.model = PeftModel.from_pretrained(self.model, peft_path, **peft_kwargs)

        self.model.eval()
        self.model.generation_config.do_sample = False


    def generate(self,
                 inputs: List[str],
                 max_out_len: int,
                 min_out_len: Optional[int] = None,
                 stopping_criteria: List[str] = [],
                 **kwargs) -> List[str]:
        messages = _convert_base_messages(inputs)
        batch_size = len(messages)

        formatted_inputs = [
            self.tokenizer.apply_chat_template(
                [{'role': 'user', 'content': prompt}],
                add_generation_prompt=True,
                tokenize=False
            ) for prompt in inputs
        ]

        tokenize_kwargs = dict(
            return_tensors='pt',
            padding=True,
            truncation=True,
            add_special_tokens=True,
            max_length=self.max_seq_len
        )

        if self.drop_middle:
            assert len(inputs) == 1
            input_ids = self.tokenizer(inputs, padding=False, truncation=False)['input_ids']
            input_ids = torch.tensor(input_ids)
            if input_ids.shape[-1] > self.max_seq_len:
                input_ids = torch.cat([input_ids[:, : self.max_seq_len // 2], input_ids[:, - self.max_seq_len // 2:]], dim=-1)
            tokens = {'input_ids': input_ids, }
        else:
            # tokens = self.tokenizer.batch_encode_plus(messages, **tokenize_kwargs)
            tokens = self.tokenizer.batch_encode_plus(formatted_inputs, **tokenize_kwargs)

        tokens = {k: v.to(self.model.device) for k, v in tokens.items()}

        generation_kwargs = self.generation_kwargs.copy()
        generation_kwargs.update(kwargs)
        stopping_criteria = list(set(stopping_criteria + self.stop_words))
        if stopping_criteria:
            generation_kwargs['stopping_criteria'] = _get_stopping_criteria(stopping_criteria, self.tokenizer, batch_size)
        if max_out_len is not None:
            generation_kwargs['max_new_tokens'] = max_out_len
        if min_out_len is not None:
            generation_kwargs['min_new_tokens'] = min_out_len
        generation_kwargs['pad_token_id'] = self.tokenizer.pad_token_id

        # step-2: conduct model forward to generate output
        print(tokens['input_ids'].shape, flush=True)
        
        output_includes_prompt = True # Default assumption for HF generate

        if self.model_type == 'llama':
            outputs = self.model.generate(**tokens, **generation_kwargs)
        elif self.model_type == 'dream':
            diffusion_config = self.diffusion_config
            if diffusion_config['steps'] > max_out_len:
                diffusion_config['steps'] = max_out_len
                print(diffusion_config, flush=True)
            
            outputs = self.model.diffusion_generate(tokens['input_ids'], attention_mask = tokens['attention_mask'],
                                                    max_new_tokens=max_out_len, **diffusion_config).sequences
        else:
            diffusion_config = self.diffusion_config
            if max_out_len % diffusion_config['block_length'] != 0:
                max_out_len = int((max_out_len // diffusion_config['block_length'] + 1) * diffusion_config['block_length'])
            # print(max_out_len)

            if diffusion_config['steps'] > max_out_len:
                diffusion_config['steps'] = max_out_len
                print(diffusion_config, flush=True)

            # Prepare RWS kwargs
            rws_kwargs = {}
            if self.reward_model is not None:
                rws_kwargs = {
                    "reward_model": self.reward_model,
                    "reward_tokenizer": self.reward_tokenizer,
                    "model_tokenizer": self.tokenizer, # Pass the main model tokenizer
                    "mu_R": self.rws_config.get('mu_R', 0.0),
                    "sigma_R": self.rws_config.get('sigma_R', 1.0),
                    "s_R": self.rws_config.get('s_R', 1.0),
                    "epsilon": self.rws_config.get('epsilon', 1e-5),
                }

            outputs = generate(self.model, tokens['input_ids'], 
                               gen_length=max_out_len, **diffusion_config,
                               **rws_kwargs # Pass RWS args
                               )
            output_includes_prompt = True # llada_generate returns full sequence (prompt + gen)

        # Debugging prompt leak
        input_len = tokens['input_ids'].shape[1]
        if isinstance(outputs, torch.Tensor):
            print(f"Wrapper Debug - Input Len: {input_len}, Output Shape: {outputs.shape}, Includes Prompt: {output_includes_prompt}", flush=True)
            
            # Only slice if the model returned the prompt AND the output is long enough
            if output_includes_prompt:
                if outputs.shape[1] > input_len:
                    outputs = outputs[:, input_len:].clone()
                else:
                    print("Wrapper Warning - Output length is not greater than input length (but expected prompt)!", flush=True)
            else:
                pass # Do not slice, outputs contains only generation
        else:
            # Handle list output if applicable (though generate usually returns Tensor)
            print(f"Wrapper Debug - Output is not Tensor: {type(outputs)}", flush=True)

        # step-3: decode the output
        decodeds = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        # Post-processing: Check if the output starts with the original prompt (Model Repetition Issue)
        new_decodeds = []
        for i, decoded in enumerate(decodeds):
            original_prompt = inputs[i]
            stripped_prompt = original_prompt.strip()
            stripped_decoded = decoded.strip()
            
            # Strategy 1: Direct strip comparison
            if stripped_decoded.startswith(stripped_prompt):
                print(f"Wrapper Debug - Detected prompt repetition (startswith) in output {i}. Stripping...", flush=True)
                # Try to remove carefully
                # Find where the stripped prompt starts in the decoded string
                start_idx = decoded.find(stripped_prompt)
                if start_idx != -1:
                    decoded = decoded[start_idx + len(stripped_prompt):]
                else:
                    # Fallback
                    decoded = decoded.replace(original_prompt, "", 1)
            
            # Strategy 2: Find original prompt near the beginning (tolerant to leading spaces/newlines)
            else:
                idx = decoded.find(original_prompt)
                if idx != -1 and idx < 50: # Found prompt within first 50 chars
                    print(f"Wrapper Debug - Found prompt at index {idx} in output {i}. Stripping...", flush=True)
                    decoded = decoded[idx + len(original_prompt):]
                elif len(stripped_prompt) > 20 and stripped_decoded.startswith(stripped_prompt[:20]):
                     # Strategy 3: Partial match start (if full match fails due to middle/end differences)
                     # If starts match, we assume repetition and try to cut blindly or smart
                     print(f"Wrapper Debug - Partial start match in output {i}. Attempting to strip...", flush=True)
                     # We suspect original_prompt is there but maybe slightly different formatting
                     # Let's try to find the longest common prefix match length? No, too complex.
                     # Let's just remove the length of original_prompt
                     # But this is risky if lengths don't match.
                     # Safer: Do nothing or try to find a large chunk.
                     pass
                     
            # Debug info if strip failed but looks suspicious
            if i < 1 and decoded.strip().startswith(original_prompt[:10].strip()):
                 print(f"Wrapper Debug - Output {i} still seems to start with prompt after stripping logic!", flush=True)
                 print(f"  Prompt start: {original_prompt[:50]!r}", flush=True)
                 print(f"  Output start: {decoded[:50]!r}", flush=True)

            new_decodeds.append(decoded)
        decodeds = new_decodeds

        if len(decodeds) > 0:
            print(f"Wrapper Debug - Final Decoded start (first 100 chars): {decodeds[0][:100]}", flush=True)

        for stop in stopping_criteria:
            decodeds = [token.split(stop)[0] for token in decodeds]

        return decodeds

    def get_token_len(self, prompt: str, add_special_tokens: bool=True) -> int:
        m = _convert_base_messages([prompt])[0]
        t = self.tokenizer(m, add_special_tokens=add_special_tokens)
        return len(t['input_ids'])
