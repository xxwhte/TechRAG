"""Fetch pinned local model artifacts. No code from model repositories is imported."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import httpx

ROOT = Path(__file__).resolve().parents[1] / "data" / "models"
E5 = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78"
MINILM = (
    "https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/"
    "resolve/1427fd652930e4ba29e8149678df786c240d8825"
)
QWEN = "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf"
ENGINE = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13417/llama-b13417-bin-win-vulkan-x64.zip"
)
MODEL_HASH = "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"


def fetch(url, name, sha):
    ROOT.mkdir(exist_ok=True, parents=True)
    target = ROOT / name
    temp = target.with_suffix(".partial")
    if target.exists():
        temp = target
    else:
        print("Downloading", name, flush=True)
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with temp.open("wb") as file:
                for block in r.iter_bytes(1024 * 1024):
                    file.write(block)
    with temp.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"SHA256 mismatch: {temp}")
    if temp != target:
        temp.replace(target)
    return target


COMPARISON = {
    "bge": (
        "Xenova/bge-m3",
        "4de13258303883538bd53b696b452bf8099f0858",
        "4f1a646a3d4f39985589e9991a717044ede8278617fe55e3d246838bc05055e9",
        "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
    ),
    "paraphrase": (
        "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
        "2c4055b12046f11709e9df2c122e59ffbdc2f900",
        "a025077dcfbb9303aa519cbfe1aff5dc997383b6ce20c8774a3660be8486fe26",
        "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441",
    ),
}


def download_comparison(names=None):
    for name, (repo, rev, graph, tokenizer) in COMPARISON.items():
        if names is not None and name not in names:
            continue
        url = f"https://huggingface.co/{repo}/resolve/{rev}"
        fetch(url + "/tokenizer.json", name + ".json", tokenizer)
        fetch(url + "/onnx/model_fp16.onnx", name + ".onnx", graph)


def download_semantic():
    download_comparison({"bge"})
    url = "https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/resolve/6f5ff65298512715a1e669753bc754d2bc8f367b"
    fetch(
        url + "/tokenizer.json",
        "bge-rerank.json",
        "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3",
    )
    fetch(
        url + "/onnx/model_fp16.onnx",
        "bge-rerank.onnx",
        "9b26f9185d2d26051f724c9fc3565e5d9614a9dd459b784c806c246232a70fe3",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows-llm", action="store_true")
    parser.add_argument("--reranker", action="store_true", help="Download MiniLM for x86 AVX2")
    parser.add_argument("--fp32", action="store_true", help="Full precision E5 for DirectML indexing")
    parser.add_argument("--compare", action="store_true", help="Download optional benchmark encoders")
    parser.add_argument("--semantic", action="store_true", help="BGE-M3 and BGE-reranker-v2-m3")
    args = parser.parse_args()
    if args.semantic:
        download_semantic()
    if args.compare:
        download_comparison()
    fetch(
        E5 + "/tokenizer.json",
        "tokenizer.json",
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    )
    fetch(E5 + "/onnx/model_quantized.onnx", "e5.onnx", MODEL_HASH)
    if args.fp32:
        fetch(
            E5 + "/onnx/model.onnx",
            "e5-float.onnx",
            "4aa845c27760e06e9a686b9d8b5d440eae4b6612cd09e5b522b716d3941f77ff",
        )
    if args.reranker:
        fetch(
            MINILM + "/tokenizer.json",
            "minilm.json",
            "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
        )
        fetch(
            MINILM + "/onnx/model_quint8_avx2.onnx",
            "minilm.onnx",
            "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
        )
    if args.windows_llm:
        archive = fetch(
            ENGINE, "vulkan.zip", "78a22d3fa72204bdba05a22a4c9a7ed9f9a2d53d6d8b4cfa5a17d5c940553d12"
        )
        with ZipFile(archive) as z:
            z.extractall(ROOT / "runtime")
        fetch(QWEN, "qwen.gguf", "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5")
    print("OK")
