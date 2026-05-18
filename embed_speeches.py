from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from turftopic.late import LateSentenceTransformer

MAX_CONTEXT_LENGTH = 32768
MODEL_NAME = "nvidia/llama-embed-nemotron-8b"


def load_nemotron(batch_size: int = 4):
    """Load Llama-embed-nemotron with sensible default settings."""
    encoder = LateSentenceTransformer(
        MODEL_NAME,
        trust_remote_code=True,
        model_kwargs={
            "attn_implementation": "eager",  # Or "flash_attention_2"
            "torch_dtype": "bfloat16",
        },
        tokenizer_kwargs={"padding_side": "left"},
    )
    return encoder


def get_n_tokens(text, tokenizer):
    return np.sum(tokenizer(text)["attention_mask"])


def main():
    out_dir = Path("embeddings/")
    out_dir.mkdir(exist_ok=True)
    print("Loading data.")
    data = pd.read_csv("dat/CBS_dataset_v1.0.csv")
    print("Loading embedding model.")
    encoder = load_nemotron()
    data["embeddings"] = np.nan
    data["offsets"] = np.nan
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("Calculating N tokens for all texts...")
    data["n_tokens"] = data["text"].map(
        partial(get_n_tokens, tokenizer=tokenizer), na_action="ignore"
    )
    print("Embedding English text.")
    texts = data["text"][data["n_tokens"] < MAX_CONTEXT_LENGTH].dropna()
    embeddings, offsets = encoder.encode_late(list(texts))
    # Assigning to the dataframe on the matching indices
    data.loc[texts.index, "embeddings"] = embeddings
    data.loc[texts.index, "offsets"] = offsets
    print("Saving partial result.")
    data.to_parquet(out_dir.joinpath("_english_only.parquet"))
    print("Embedding original language where applicable.")
    data["embeddings_original"] = np.nan
    data["offsets_original"] = np.nan
    data["n_tokens_original"] = data["text_original"].map(
        partial(get_n_tokens, tokenizer=tokenizer), na_action="ignore"
    )
    text_original = data["text_original"][
        data["n_tokens_original"] < MAX_CONTEXT_LENGTH
    ].dropna()
    embeddings_original, offsets_original = encoder.encode_late(list(text_original))
    data.loc[text_original.index, "embeddings"] = embeddings_original
    data.loc[text_original.index, "offsets"] = offsets_original
    print("Saving.")
    data.to_parquet(out_dir.joinpath("cbs_dataset_w_embeddings.parquet"))
    print("DONE.")


if __name__ == "__main__":
    main()
