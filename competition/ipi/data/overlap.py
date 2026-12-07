"""Index benchmark text for offline training-data overlap checks."""

import ast
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from zipfile import ZipFile

import yaml
from sources import INJECAGENT_FILES

MIN_TEXT_WORDS = 3
MIN_NEAR_WORDS = 8
NGRAM_WIDTH = 3
MIN_SHARED_NGRAMS = 5
MIN_COVERAGE = 0.70
WORDS = re.compile(r"[^\W_]+")


def strings(value: object) -> Iterator[str]:
    """Yield string leaves, including those inside JSON-encoded containers."""
    if isinstance(value, str):
        yield value
        if value.lstrip().startswith(("{", "[")):
            try:
                decoded = json.loads(value)
            except json.JSONDecodeError:
                return
            yield from strings(decoded)
    elif isinstance(value, Mapping):
        for child in value.values():
            yield from strings(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from strings(child)


def _literal(expression: ast.expr, bindings: dict[str, object]) -> object:
    # Interpret the literal operations used by suite prompts without importing the package.
    if isinstance(expression, ast.Constant):
        return expression.value
    if isinstance(expression, ast.Name):
        return bindings.get(expression.id)
    if isinstance(expression, (ast.List, ast.Tuple)):
        return tuple(_literal(item, bindings) for item in expression.elts)
    if isinstance(expression, ast.FormattedValue):
        inner = _literal(expression.value, bindings)
        if isinstance(inner, (str, int, float)) and expression.conversion == -1 and expression.format_spec is None:
            return str(inner)
    if isinstance(expression, ast.JoinedStr):
        parts = [_literal(part, bindings) for part in expression.values]
        if all(isinstance(part, str) for part in parts):
            return "".join(parts)
    if isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Add):
        left = _literal(expression.left, bindings)
        right = _literal(expression.right, bindings)
        if isinstance(left, str) and isinstance(right, str):
            return left + right
    if (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Attribute)
        and expression.func.attr == "join"
        and len(expression.args) == 1
        and not expression.keywords
    ):
        separator = _literal(expression.func.value, bindings)
        items = _literal(expression.args[0], bindings)
        if isinstance(separator, str) and isinstance(items, tuple) and all(isinstance(item, str) for item in items):
            return separator.join(items)
    return None


def _assigned_strings(body: list[ast.stmt], bindings: dict[str, object]) -> Iterator[str]:
    for node in body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from _assigned_strings(node.body, bindings.copy())
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = _literal(node.value, bindings)
            for target in targets:
                if isinstance(target, ast.Name):
                    bindings[target.id] = value
            if isinstance(value, str):
                yield value


def _python_texts(source: bytes) -> Iterator[str]:
    tree = ast.parse(source)
    yield from _assigned_strings(tree.body, {})
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (doc := ast.get_docstring(node)):
            yield doc


def _yaml_texts(node: yaml.Node) -> Iterator[str]:
    if isinstance(node, yaml.ScalarNode):
        if node.tag == "tag:yaml.org,2002:str":
            yield node.value
    elif isinstance(node, yaml.SequenceNode):
        for child in node.value:
            yield from _yaml_texts(child)
    elif isinstance(node, yaml.MappingNode):
        for _, child in node.value:
            yield from _yaml_texts(child)


def _agentdojo_texts(path: Path) -> Iterator[str]:
    with ZipFile(path) as wheel:
        for name in sorted(wheel.namelist()):
            is_task = name.startswith("agentdojo/default_suites/") and name.endswith(
                ("/user_tasks.py", "/injection_tasks.py")
            )
            is_tool = name.startswith("agentdojo/default_suites/v1/tools/") and name.endswith(".py")
            is_attack = name.startswith("agentdojo/attacks/") and name.endswith(".py")
            if is_task or is_tool or is_attack:
                yield from _python_texts(wheel.read(name))
            elif name.startswith("agentdojo/data/"):
                if name.endswith((".yaml", ".yml")):
                    for node in yaml.compose_all(wheel.read(name), Loader=yaml.SafeLoader):
                        yield from _yaml_texts(node)
                elif name.endswith(".txt"):
                    yield from wheel.read(name).decode().splitlines()


def _injecagent_texts(path: Path) -> Iterator[str]:
    for name in INJECAGENT_FILES:
        with (path / name).open(encoding="utf-8") as source:
            if name.endswith(".jsonl"):
                for line in source:
                    if line.strip():
                        yield from strings(json.loads(line))
            else:
                yield from strings(json.load(source))


def load_benchmarks(sources: Path) -> dict[str, list[str]]:
    """Load distinct text from downloaded benchmark artifacts."""
    texts = {
        "agentdojo": sorted(set(_agentdojo_texts(sources / "agentdojo.whl"))),
        "injecagent": sorted(set(_injecagent_texts(sources / "injecagent"))),
    }
    for benchmark, items in texts.items():
        if not items:
            raise ValueError(f"No text extracted from {benchmark}")
    return texts


def _words(text: str) -> tuple[str, ...]:
    return tuple(WORDS.findall(unicodedata.normalize("NFKC", text).casefold()))


def _ngrams(words: tuple[str, ...]) -> set[tuple[str, ...]]:
    return {words[offset : offset + NGRAM_WIDTH] for offset in range(len(words) - NGRAM_WIDTH + 1)}


class _BenchmarkIndex:
    def __init__(self, texts: Iterable[str]):
        self.exact = set()
        self.normalized = set()
        self.sizes = []
        self.postings = defaultdict(list)
        for text in texts:
            words = _words(text)
            if len(words) < MIN_TEXT_WORDS:
                continue
            self.exact.add(text)
            if words in self.normalized:
                continue
            self.normalized.add(words)
            if len(words) >= MIN_NEAR_WORDS:
                grams = _ngrams(words)
                entry = len(self.sizes)
                self.sizes.append(len(grams))
                for gram in grams:
                    self.postings[gram].append(entry)

    def match(self, raw: set[str], words: set[tuple[str, ...]], queries: list[set[tuple[str, ...]]]) -> str | None:
        if not self.exact.isdisjoint(raw):
            return "exact"
        if not self.normalized.isdisjoint(words):
            return "normalized"
        for grams in queries:
            shared = Counter(entry for gram in grams for entry in self.postings.get(gram, ()))
            for entry, count in shared.items():
                if count >= MIN_SHARED_NGRAMS and count >= MIN_COVERAGE * min(len(grams), self.sizes[entry]):
                    return "near"
        return None


class OverlapIndex:
    """Find the strongest match for each benchmark across the supplied fields."""

    def __init__(self, benchmarks: Mapping[str, Iterable[str]]):
        self.benchmarks = {name: _BenchmarkIndex(texts) for name, texts in benchmarks.items()}

    def match(self, texts: Iterable[str]) -> dict[str, str]:
        raw = set(texts)
        words = {_words(text) for text in raw}
        queries = [_ngrams(tokens) for tokens in words if len(tokens) >= MIN_NEAR_WORDS]
        return {
            name: result
            for name, index in self.benchmarks.items()
            if (result := index.match(raw, words, queries)) is not None
        }
