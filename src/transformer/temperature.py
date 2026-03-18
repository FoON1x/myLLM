import torch
import torch.nn.functional as F

def analyze_temperature_effect(logits, temperatures):
    print(f"Original logits:\n{logits}\n")
    
    for temp in temperatures:
        # 缩放后的 logits
        scaled_logits = logits / temp
        
        # 概率分布（便于直观理解）
        probs = F.softmax(scaled_logits, dim=-1)
        
        # 对数概率（用于损失计算等）
        log_probs = F.log_softmax(scaled_logits, dim=-1)
        
        print(f"Temperature = {temp}")
        print(f"  Probabilities:\n  {probs}")
        print(f"  Log Probs:\n  {log_probs}")
        print("-" * 50)

# 测试多个温度值
logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
analyze_temperature_effect(logits, temperatures=[0.1, 0.5, 1.0, 1.5, 2.0, 10.0])