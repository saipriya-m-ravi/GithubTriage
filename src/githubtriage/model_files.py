"""The embedding model's files, pinned to one exact revision (slice 7 module 10).

    python -m githubtriage.model_files /opt/models     # the Docker build runs this

fastembed on its own downloads a repository's CURRENT files: if the
publisher pushes new weights under the same name, the next install embeds
differently and every stored vector quietly stops matching new ones. So we
download one commit (REVISION) ourselves and point fastembed at that folder.

REVISION is the commit the existing index was embedded with (the files that
were already in .githubtriage/models). Changing it means re-embedding the
whole index (index_issues.py), not just a new image.

No import of githubtriage.config here: the Docker build calls this with no
.env and no secrets, and Settings() refuses to load without GROQ_API_KEY.
"""

import sys
from pathlib import Path

REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"
REVISION = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
# Only what fastembed reads (the same files it fetched for the local index).
FILES = [
    "config.json",
    "model_optimized.onnx",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def model_path(cache_dir: Path) -> Path:
    """The folder holding the pinned files, downloading them if missing.

    With HF_HUB_OFFLINE=1 (set in the image) nothing is downloaded: the files
    baked in at build time are used, or it fails loudly — never a silent
    download of something else at run time.
    """
    # Files already there → use them, with no call at all. Found live: even
    # with every file cached, snapshot_download + allow_patterns first asks the
    # Hub for the file list — in the offline image that failed; without the
    # offline flag it would have been a silent network call on every start.
    folder = (
        Path(cache_dir) / f"models--{REPO.replace('/', '--')}" / "snapshots" / REVISION
    )
    if all((folder / name).is_file() for name in FILES):
        return folder

    from huggingface_hub import snapshot_download  # heavy: only when used

    return Path(
        snapshot_download(
            repo_id=REPO,
            revision=REVISION,
            cache_dir=str(cache_dir),
            allow_patterns=FILES,
        )
    )


if __name__ == "__main__":
    print(model_path(Path(sys.argv[1])))
