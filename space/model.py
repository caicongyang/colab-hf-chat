import json
import os

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

DEFAULT_MODEL = "Xenova/distilbert-base-uncased-finetuned-sst-2-english"
DEFAULT_REVISION = "0b6928efcb76139cae2c6881d49cda67fe119f42"


class Classifier:
    def __init__(self):
        self.model_id = os.getenv("MODEL_ID", DEFAULT_MODEL)
        revision = os.getenv("MODEL_REVISION") or (
            DEFAULT_REVISION if self.model_id == DEFAULT_MODEL else None
        )
        model_file = os.getenv("MODEL_FILE", "onnx/model_quantized.onnx")
        tokenizer_path = hf_hub_download(self.model_id, "tokenizer.json", revision=revision)
        config_path = hf_hub_download(self.model_id, "config.json", revision=revision)
        with open(config_path, encoding="utf-8") as config:
            self.labels = json.load(config)["id2label"]
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            hf_hub_download(self.model_id, model_file, revision=revision),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, text):
        encoded = self.tokenizer.encode(text)
        inputs = {
            "input_ids": encoded.ids,
            "attention_mask": encoded.attention_mask,
            "token_type_ids": encoded.type_ids,
        }
        logits = self.session.run(None, {
            item.name: np.asarray([inputs[item.name]], dtype=np.int64)
            for item in self.session.get_inputs()
        })[0][0]
        scores = np.exp(logits - logits.max())
        scores /= scores.sum()
        index = int(scores.argmax())
        return {"model": self.model_id, "label": self.labels[str(index)], "score": float(scores[index])}
