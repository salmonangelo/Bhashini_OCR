import os
import json
from typing import List, Dict

class Vocabulary:
    def __init__(self, chars: List[str] = None):
        """
        Initialize the Vocabulary class.
        
        Args:
            chars (List[str], optional): Additional characters to seed the vocabulary.
        """
        self.blank_token = "[BLANK]"
        self.char2idx: Dict[str, int] = {}
        self.idx2char: Dict[int, str] = {}
        
        # 1. Add CTC blank token at index 0 (standard for CTC loss in PyTorch)
        self.add_char(self.blank_token)
        
        # 2. Prepopulate standard characters
        self._prepopulate()
        
        # 3. Add custom characters if provided
        if chars:
            for char in chars:
                self.add_char(char)

    def _prepopulate(self):
        """Prepopulate the vocabulary with standard character blocks to prevent Out-Of-Vocabulary issues."""
        # Space
        self.add_char(" ")
        
        # English letters (lowercase and uppercase)
        for char in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ":
            self.add_char(char)
            
        # Digits
        for char in "0123456789":
            self.add_char(char)
            
        # Standard Punctuation
        for char in '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~':
            self.add_char(char)
            
        # Devanagari (Hindi) block: U+0900 to U+097F
        for code in range(0x0900, 0x0980):
            self.add_char(chr(code))
            
        # Tamil block: U+0B80 to U+0BFF
        for code in range(0x0B80, 0x0C00):
            self.add_char(chr(code))

    def add_char(self, char: str):
        """Add a character to the vocabulary if it is not already present."""
        if char not in self.char2idx:
            idx = len(self.char2idx)
            self.char2idx[char] = idx
            self.idx2char[idx] = char

    def build_vocab(self, texts: List[str]):
        """
        Build the vocabulary by extracting all characters from a list of text labels.
        
        Args:
            texts (List[str]): List of training text labels.
        """
        for text in texts:
            for char in text:
                self.add_char(char)

    def encode(self, text: str) -> List[int]:
        """
        Encode a text string into a list of vocabulary indices.
        
        Args:
            text (str): Input text string.
            
        Returns:
            List[int]: List of character indices.
        """
        indices = []
        for char in text:
            if char in self.char2idx:
                indices.append(self.char2idx[char])
            # Silently ignore unsupported characters
        return indices

    def decode(self, indices: List[int], remove_blank: bool = True) -> str:
        """
        Decode a list of vocabulary indices back into a text string.
        
        Args:
            indices (List[int]): List of character indices.
            remove_blank (bool): Whether to filter out the CTC blank token.
            
        Returns:
            str: Decoded text string.
        """
        chars = []
        for idx in indices:
            idx_val = int(idx)
            char = self.idx2char.get(idx_val, "")
            if char == self.blank_token:
                if not remove_blank:
                    chars.append(char)
            else:
                chars.append(char)
        return "".join(chars)

    def save(self, filepath: str):
        """Save the vocabulary mapping to a JSON file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        data = {
            "char2idx": self.char2idx,
            "idx2char": {str(k): v for k, v in self.idx2char.items()}
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    @classmethod
    def load(cls, filepath: str) -> "Vocabulary":
        """Load a vocabulary mapping from a JSON file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Vocabulary file not found at: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        vocab = cls()
        vocab.char2idx = data["char2idx"]
        vocab.idx2char = {int(k): v for k, v in data["idx2char"].items()}
        return vocab

    def __len__(self) -> int:
        """Return the size of the vocabulary."""
        return len(self.char2idx)
