import torch
import numpy as np

class ManualQueryEncoder:
    def __init__(self, model_name: str, device: torch.device):
        from transformers import AutoTokenizer, AutoModelForMaskedLM
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model     = AutoModelForMaskedLM.from_pretrained(model_name).to(device)
        self.model.eval()
        self.device    = device

    def encode(self, text: str) -> dict[str, float]:
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=512
        )
        inputs = {k: v.to(self.device) for k,v in inputs.items()}
        with torch.no_grad():
            logits     = self.model(**inputs).logits
            activation = torch.relu(logits)
            activation = torch.log1p(activation)
            sparse_vec = activation.max(dim=1).values.squeeze(0).cpu().numpy()

        idxs = np.where(sparse_vec > 0)[0]
        return { str(int(i)): float(sparse_vec[i]) for i in idxs }
