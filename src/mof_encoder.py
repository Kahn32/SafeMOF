import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

class MOFSequenceEncoder(nn.Module):
    """
    Experimental branch using a pre-trained SMILES transformer (ChemBERTa)
    to capture chemical sequence context for MOFs.
    """
    def __init__(self, model_name="DeepChem/ChemBERTa-77M-MTR"):
        super(MOFSequenceEncoder, self).__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name)
        
        # We'll freeze the transformer for faster training initially
        for param in self.transformer.parameters():
            param.requires_grad = False
            
        self.out_dim = self.transformer.config.hidden_size

    def forward(self, smiles_list):
        # Handle empty SMILES or non-SMILES cases
        smiles_list = [s if s and len(str(s)) > 1 else "C" for s in smiles_list]
        
        tokens = self.tokenizer(smiles_list, return_tensors='pt', padding=True, truncation=True)
        # Move to same device as model
        tokens = {k: v.to(next(self.transformer.parameters()).device) for k, v in tokens.items()}
        
        outputs = self.transformer(**tokens)
        # Use CLS token embedding (standard for pooled context)
        embeddings = outputs.last_hidden_state[:, 0, :]
        return embeddings

if __name__ == "__main__":
    # Test
    encoder = MOFSequenceEncoder()
    test_smiles = ["O.[Ba].[Cu].[O-]C=O", "Cu3C9H14I4NS"]
    emb = encoder(test_smiles)
    print(f"Sequence Embedding Shape: {emb.shape}")
