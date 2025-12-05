import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple, Union

class RWSSampler:
    """
    Reward-Weighted Sampling (RWS) for Masked Diffusion LLMs.
    Ref: Reward-Weighted Sampling: Enhancing Non-Autoregressive Characteristics in Masked Diffusion LLMs
    """
    def __init__(
        self,
        model,
        tokenizer,
        reward_model,
        mask_token_id: int,
        mu_R: float = 0.0,
        sigma_R: float = 1.0,
        s_R: float = 1.0,
        epsilon: float = 1e-5,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        初始化 RWS 采样器
        
        Args:
            model: 掩码扩散模型 (如 LLaDA)
            tokenizer: 分词器
            reward_model: 外部奖励模型 (可以是包装好的函数或类)
            mask_token_id: [MASK] token 的 ID
            mu_R: 奖励分均值 (用于归一化)
            sigma_R: 奖励分标准差 (用于归一化)
            s_R: Reward Scale (奖励缩放因子)
            epsilon: 数值稳定极小值
        """
        self.model = model
        self.tokenizer = tokenizer
        self.reward_model = reward_model
        self.mask_token_id = mask_token_id
        
        # RWS 超参数
        self.mu_R = mu_R
        self.sigma_R = sigma_R
        self.s_R = s_R
        self.epsilon = epsilon
        self.device = device

    def compute_scheduler(self, steps: int, method="cosine") -> List[int]:
        """
        计算每一步需要保留的 mask 数量 (Mask Schedule)
        """
        # 简单的 Cosine 调度器，决定每个时间步应该 mask 多少 token
        # 1.0 -> 0.0
        t = torch.linspace(1, 0, steps + 1)
        if method == "cosine":
            mask_ratio = torch.cos(t * 0.5 * np.pi)
        else:
            mask_ratio = t
            
        return mask_ratio

    @torch.no_grad()
    def generate(
        self, 
        prompt_ids: torch.Tensor, 
        seq_len: int, 
        steps: int = 50
    ):
        """
        执行 RWS 采样循环
        
        Args:
            prompt_ids: 输入的提示词 IDs (Batch=1)
            seq_len: 目标生成的总长度 (Prompt + Response)
            steps: 扩散步数 T
        """
        batch_size = prompt_ids.shape[0]
        
        # 初始化: Prompt 保持不变，其余部分全填充为 [MASK]
        # x^{(T)}
        current_ids = torch.full((batch_size, seq_len), self.mask_token_id, device=self.device, dtype=torch.long)
        prompt_len = prompt_ids.shape[1]
        current_ids[:, :prompt_len] = prompt_ids
        
        # 获取调度器 (每个时间步允许 Mask 的比例)
        mask_ratios = self.compute_scheduler(steps)
        
        print(f"Starting RWS Sampling with {steps} steps...")
        
        for t in range(steps):
            # 当前属于倒数第几步 (Step T -> 1)
            # t=0 对应 scheduler 的开始，t=steps-1 对应结束
            
            # 1. 预测 (Prediction)
            # model output should have logits: [Batch, Seq_Len, Vocab]
            outputs = self.model(input_ids=current_ids)
            logits_t = outputs.logits 
            
            # 识别当前哪些位置是 Mask
            mask_indices = (current_ids == self.mask_token_id) # [Batch, Seq_Len]
            
            # ------------------------------------------------------------
            # RWS 核心逻辑开始
            # ------------------------------------------------------------
            
            # 2. 构建潜在全序列 (Drafting / Potential Full Sequence \tilde{x}_0)
            # 对当前 Logits 取 Argmax
            predicted_tokens = torch.argmax(logits_t, dim=-1)
            
            # 创建草稿：复制当前状态，并将所有 Mask 位置临时填入 Argmax 的词
            draft_ids = current_ids.clone()
            draft_ids[mask_indices] = predicted_tokens[mask_indices]
            
            # 3. 奖励评估 (Reward Evaluation)
            # 解码为文本
            draft_text = self.tokenizer.batch_decode(draft_ids, skip_special_tokens=True)[0]
            
            # 获取原始分数 (可能非常慢，取决于 RM 大小)
            # 这里的 get_score 需要处理 prompt + response 格式
            r_raw = self.reward_model.get_score(draft_text)
            
            # 归一化
            r_norm = (r_raw - self.mu_R) / self.sigma_R
            
            # 4. Logit 缩放 (Reward-Weighted Logit Scaling)
            # 公式: L' = L * s_R * sqrt(sigmoid(r) + epsilon)
            # 注意: Logits 既有正也有负，乘法缩放本质上是改变分布的锐度(Temperature的倒数)
            
            sigmoid_r = torch.sigmoid(torch.tensor(r_norm, device=self.device))
            scale_factor = self.s_R * torch.sqrt(sigmoid_r + self.epsilon)
            
            # 应用缩放
            scaled_logits = logits_t * scale_factor
            
            # ------------------------------------------------------------
            # RWS 核心逻辑结束，进入常规掩码扩散更新步骤 (Guided Sampling)
            # ------------------------------------------------------------
            
            # 5. 引导式采样 (Guided Token Selection)
            # 计算 Token 置信度 (Confidence)
            probs = torch.softmax(scaled_logits, dim=-1)
            
            # 获取每个位置上，预测概率最大的那个 token 的概率值作为该位置的置信度
            # values: [Batch, Seq_Len], indices: [Batch, Seq_Len]
            sampled_probs, sampled_ids = torch.max(probs, dim=-1)
            
            # 仅在 Mask 区域进行更新逻辑判断
            # 将非 Mask 区域 (Prompt 或已生成的词) 的置信度设为无穷大，保证它们不会被重新 Mask
            # (除非是双向细化模型，这里假设是标准的 MaskGit 流程)
            confidence = sampled_probs.clone()
            confidence[~mask_indices] = 100.0 
            
            # 计算下一步应该保留多少个 Mask
            # 比如当前是第 t 步，总共 N 个 Mask。下一步 mask 数量应该减少。
            # 使用简单的调度器逻辑：
            num_total_masks = (seq_len - prompt_len)
            # 当前步的目标 mask 比例
            ratio = mask_ratios[t+1] # t goes 0 to steps-1. 
            num_to_keep_masked = int(num_total_masks * ratio)
            
            # 我们需要 unmask 的数量 = 当前 masked 数量 - 目标 masked 数量
            # 但在 MaskGit 中，通常是：对所有位置排序，置信度最低的 num_to_keep_masked 个位置保持 Mask
            
            # 对置信度加一点随机噪声防止平局 (Gumbel noise based approach or simple noise)
            # 这里遵循 MaskGit 标准: select tokens with high confidence
            
            # 找到置信度最低的 k 个位置，这些位置保持 [MASK]
            # 也就是置信度高的位置，其对应的 Mask 被填入 sampled_ids
            threshold_len = num_to_keep_masked
            
            if threshold_len == 0:
                # 最后一步，全部填上
                current_ids = sampled_ids
            else:
                # 获取置信度最低的 top-k 索引
                # topk(largest=False) -> smallest
                topk_values, topk_indices = torch.topk(confidence, k=threshold_len, dim=-1, largest=False)
                
                # 先假设所有位置都更新为预测值
                new_ids = sampled_ids.clone()
                
                # 然后把置信度最低的那些位置，重新置为 Mask (或者保持 Mask)
                # 注意: topk_indices 是 [Batch, K]
                batch_indices = torch.arange(batch_size, device=self.device).unsqueeze(1)
                new_ids[batch_indices, topk_indices] = self.mask_token_id
                
                # 把 Prompt 部分还原 (防止被误操作)
                new_ids[:, :prompt_len] = prompt_ids
                
                current_ids = new_ids
            
            # 打印调试信息
            if t % 10 == 0 or t == steps - 1:
                print(f"Step {t+1}/{steps} | Reward Raw: {r_raw:.4f} | Scale: {scale_factor.item():.4f} | Masks Left: {threshold_len}")

        return self.tokenizer.batch_decode(current_ids, skip_special_tokens=True)[0]

# ==========================================
# 以下是 Mock 组件，用于测试代码结构是否正确
# ==========================================

class MockTokenizer:
    def batch_decode(self, token_ids, skip_special_tokens=True):
        # 简单模拟 decode，实际返回并不重要，只要 RewardModel 能跑
        return ["The cat sat on the mat logic test."]

class MockModelOutput:
    def __init__(self, logits):
        self.logits = logits

class MockLLaDAModel(torch.nn.Module):
    def __init__(self, vocab_size=1000, hidden_dim=256):
        super().__init__()
        self.vocab_size = vocab_size
        self.linear = torch.nn.Linear(10, vocab_size) # Dummy
        
    def forward(self, input_ids):
        batch, seq = input_ids.shape
        # 生成随机 Logits 模拟预测
        random_logits = torch.randn(batch, seq, self.vocab_size)
        return MockModelOutput(random_logits)

class MockRewardModel:
    def get_score(self, text: str) -> float:
        # 模拟：随机返回一个 reward 分数
        # 实际中这里会调用 Skywork/Eurus 等 Reward Model
        import random
        return random.uniform(-2.0, 5.0)

# ==========================================
# 主执行函数
# ==========================================
if __name__ == "__main__":
    # 配置
    VOCAB_SIZE = 32000
    MASK_ID = 31999
    SEQ_LEN = 20
    
    # 初始化组件
    model = MockLLaDAModel(vocab_size=VOCAB_SIZE)
    tokenizer = MockTokenizer()
    reward_model = MockRewardModel()
    
    # 初始化 RWS 采样器
    rws = RWSSampler(
        model=model,
        tokenizer=tokenizer,
        reward_model=reward_model,
        mask_token_id=MASK_ID,
        mu_R=1.0,     # 假设验证集均值
        sigma_R=2.0,  # 假设验证集方差
        s_R=1.5,      # 缩放强度
        epsilon=1e-5
    )
    
    # 模拟输入 Prompt
    prompt = torch.tensor([[1, 2, 3, 4, 5]]) # "The cat"
    
    # 运行生成
    result = rws.generate(prompt, seq_len=SEQ_LEN, steps=10)
    print(f"\nFinal Generation: {result}")
