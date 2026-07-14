import torch
from typing import List

def edit_distance(s1: List, s2: List) -> int:
    """
    Standard Levenshtein distance between two sequences (either strings, characters, or words).
    
    Args:
        s1: First sequence.
        s2: Second sequence.
        
    Returns:
        int: Edit distance (number of insertions, deletions, and substitutions).
    """
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
        
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i-1] == s2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = min(
                    dp[i-1][j] + 1,    # Deletion
                    dp[i][j-1] + 1,    # Insertion
                    dp[i-1][j-1] + 1   # Substitution
                )
    return dp[m][n]

def ctc_greedy_decode(log_probs: torch.Tensor, vocab) -> List[str]:
    """
    Decodes predictions greedily by collapsing consecutive duplicate indices 
    and filtering out the CTC blank token (index 0).
    
    Args:
        log_probs (torch.Tensor): Log probabilities shape (Seq_Len, Batch, Vocab_Size)
        vocab (Vocabulary): Vocabulary instance to convert indices to text labels.
        
    Returns:
        List[str]: List of decoded text strings (length equal to batch size).
    """
    # log_probs has shape (T, B, C) -> get index of max probability per time step (T, B)
    max_indices = log_probs.argmax(dim=2)
    
    # Transpose to shape (B, T) to iterate over batch items
    max_indices = max_indices.t().cpu().numpy()
    
    decoded_texts = []
    for seq in max_indices:
        collapsed = []
        prev = None
        for idx in seq:
            if idx != prev:
                collapsed.append(int(idx))
                prev = idx
                
        # Filter out CTC blank token (which is at index 0)
        final_indices = [idx for idx in collapsed if idx != 0]
        
        # Decode index sequence using Vocabulary
        text = vocab.decode(final_indices)
        decoded_texts.append(text)
        
    return decoded_texts

def compute_cer(preds: List[str], targets: List[str]) -> float:
    """
    Calculate Character Error Rate (CER) over a batch of predictions and targets.
    CER = Total Edit Distance of characters / Total characters in targets.
    
    Args:
        preds (List[str]): Predicted texts.
        targets (List[str]): Target ground-truth texts.
        
    Returns:
        float: Character Error Rate.
    """
    total_dist = 0
    total_len = 0
    for p, t in zip(preds, targets):
        total_dist += edit_distance(list(p), list(t))
        total_len += max(1, len(t))
    return total_dist / total_len

def compute_wer(preds: List[str], targets: List[str]) -> float:
    """
    Calculate Word Error Rate (WER) over a batch of predictions and targets.
    WER = Total Edit Distance of words / Total words in targets.
    
    Args:
        preds (List[str]): Predicted texts.
        targets (List[str]): Target ground-truth texts.
        
    Returns:
        float: Word Error Rate.
    """
    total_dist = 0
    total_len = 0
    for p, t in zip(preds, targets):
        p_words = p.split()
        t_words = t.split()
        total_dist += edit_distance(p_words, t_words)
        total_len += max(1, len(t_words))
    return total_dist / total_len
