"""Explicit configuration and run-local paths. External cache roots are read-only."""

import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def same_json(value, path):
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f"Existing artifact uses different inputs/settings: {path}")


@dataclass
class Context:
    config: dict
    config_path: Path
    data: Path
    cache: Path
    output: Path
    datasets: list
    methods: list
    embedding_roots: list = field(default_factory=list)
    annotation_roots: list = field(default_factory=list)
    artifact_roots: dict = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        path,
        *,
        data=None,
        cache=None,
        output=None,
        datasets=None,
        methods=None,
        embedding_roots=(),
        annotation_roots=(),
        artifact_roots=None,
    ):
        path = Path(path).resolve()
        config = json.loads(path.read_text())
        if config.get("schema_version") != 1:
            raise ValueError("Unsupported benchmark config version")
        for name, method in config["methods"].items():
            revision = method["revision"]
            if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
                raise ValueError(f"{name}: pin an exact commit revision")
        for name in datasets or config["datasets"]:
            if name not in config["datasets"]:
                raise ValueError(f"Unknown dataset: {name}")
        for name in methods or config["methods"]:
            if name not in config["methods"]:
                raise ValueError(f"Unknown method: {name}")

        def resolve(override, key):
            return (
                Path(override).resolve()
                if override
                else (path.parent / config["paths"][key]).resolve()
            )

        result = cls(
            config,
            path,
            resolve(data, "data"),
            resolve(cache, "cache"),
            resolve(output, "output"),
            list(datasets or config["datasets"]),
            list(methods or config["methods"]),
            [Path(p).resolve() for p in embedding_roots],
            [Path(p).resolve() for p in annotation_roots],
            {k: [Path(p).resolve() for p in v] for k, v in (artifact_roots or {}).items()},
        )
        protected = [
            result.data,
            *result.embedding_roots,
            *result.annotation_roots,
            *(p for roots in result.artifact_roots.values() for p in roots),
        ]
        for writable in [result.cache, result.output]:
            for source in protected:
                if writable.is_relative_to(source) or source.is_relative_to(writable):
                    raise ValueError(
                        f"Writable path overlaps an input/cache source: {writable} and {source}"
                    )
        if result.output.is_relative_to(result.cache) or result.cache.is_relative_to(result.output):
            raise ValueError("Output and cache directories must be disjoint")
        return result

    def split(self, dataset, split):
        return self.data / dataset / f"{split}.csv"

    def folder(self, method, dataset=None):
        root = self.output / method
        return root / dataset if dataset else root

    def embedding_folder(self, dataset):
        return self.cache / "gemini_embeddings" / dataset

    def dictionary(self, method, dataset):
        folder = self.folder(method, dataset) if method == "hypothesaes" else self.folder(method)
        return folder / "concept_dict.json"

    def environment(self):
        packages = {}
        for name in [
            "numpy",
            "scipy",
            "pandas",
            "scikit-learn",
            "torch",
            "transformers",
            "huggingface-hub",
            "google-genai",
            "openai",
            "hypothesaes",
            "uce",
        ]:
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        root = Path(__file__).resolve().parent
        files = {str(path.relative_to(root)): sha256(path) for path in sorted(root.rglob("*.py"))}
        files["annotation_prompt.txt"] = sha256(root / "annotation_prompt.txt")
        spec = importlib.util.find_spec("uce")
        library = {}
        if spec and spec.origin:
            library_root = Path(spec.origin).parent
            library = {
                str(path.relative_to(library_root)): sha256(path)
                for path in sorted(library_root.glob("*.py"))
            }
        return dict(
            python=sys.version,
            platform=platform.platform(),
            packages=packages,
            source_files=files,
            analysis_library_files=library,
        )

    def freeze(self):
        config_file = self.output / "config.json"
        same_json(self.config, config_file)
        save_json(self.config, config_file)
        environment = self.environment()
        save_json(
            environment, self.output / "provenance" / f"environment-{identity(environment)}.json"
        )
