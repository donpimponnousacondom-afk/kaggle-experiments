"""Check the downloadable artifact, source patches and local documentation links."""

import hashlib
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import unquote, urlsplit

import nbformat
import pytest
from markdown_it import MarkdownIt

from qwen4.scripts import check_patches, make_notebook
from qwen4.src import assets, server

REPO = make_notebook.ROOT.parent


def load_notebook():
    n = nbformat.read(make_notebook.NOTEBOOK, as_version=4)
    nbformat.validate(n)
    return {cell.id: cell.source for cell in n.cells if cell.cell_type == "code"}


def test_notebook_is_clean_and_fresh():
    path = make_notebook.NOTEBOOK
    assert path.read_text() == make_notebook.serialized()
    assert "import kaggle_secrets" not in path.read_text()
    book = nbformat.read(path, as_version=4)
    for cell in book.cells:
        if cell.cell_type == "code":
            assert not cell.outputs and cell.execution_count is None
            compile(cell.source, cell.id, "exec")


def test_standalone_imports_and_cli():
    book = load_notebook()
    namespace = {}
    exec(book["settings"], namespace)
    with pytest.raises(RuntimeError, match="Run this notebook on Kaggle"):
        exec(book["launch"].replace("/kaggle/working", "/nonexistent/qwen4-test"), namespace)
    assert namespace["PROFILE"] == "q6-ram"
    assert not namespace["KIT_SHA256"] and not namespace["PREPARE_ONLY"]
    assert namespace["REQUEST"] == server.REQUEST
    for mode in ("q6-ram", "q6"):
        params = Path("kit"), Path("model"), mode, 31084
        assert namespace["command"](*params) == server.command(*params)


def test_cell_flows_without_io(tmp_path):
    cells = load_notebook()
    ns = {}
    exec(cells["settings"], ns)
    helpers, start = cells["launch"].split("# Start the configured session")
    exec(helpers, ns)
    launch = start.replace("/kaggle/working", str(tmp_path)).replace(
        "/kaggle/input", str(tmp_path)
    )
    mocked = [
        "prepare_kit",
        "save_kit",
        "prepare_weights",
        "require_t4s",
        "check_memory",
        "ChatSession",
    ]
    ns.update({key: Mock(name=key) for key in mocked})
    ns["PREPARE_ONLY"] = True
    exec(launch, ns)
    ns["prepare_kit"].assert_called_once()
    ns["save_kit"].assert_called_once()
    ns["prepare_weights"].assert_not_called()
    ns["require_t4s"].assert_not_called()
    ns["PREPARE_ONLY"] = False
    exec(launch, ns)
    ns["require_t4s"].assert_called_once()
    ns["check_memory"].assert_called_once()
    ns["prepare_weights"].assert_called_once()
    ns["ChatSession"].assert_called_once()
    session = ns["session"]
    exec(launch, ns)
    session.close.assert_called_once()


def test_fresh_kernel_launch(tmp_path):
    cells = load_notebook()
    launch = cells["launch"].replace("/kaggle/working", str(tmp_path))
    with pytest.raises(RuntimeError, match="Run the settings cell first"):
        exec(launch, {})
    with pytest.raises(RuntimeError, match="finish Prepare and launch"):
        exec(cells["first-chat"], {})
    ns = {}
    exec(cells["settings"], ns)
    with patch.object(subprocess, "check_output", return_value="Tesla T4\n") as probe:
        with pytest.raises(RuntimeError, match="Choose the dual T4 accelerator"):
            exec(launch, ns)
        probe.assert_called_once()
        assert probe.call_args.args[0][0] == "nvidia-smi"


def test_patch_inventory():
    files = {
        f.relative_to(check_patches.PATCHES).with_suffix("").as_posix()
        for f in check_patches.PATCHES.rglob("*.patch")
    }
    covered = {name for group in check_patches.GROUPS.values() for name in group}
    assert files == covered | {"qwen4-dflash2-upstream"}
    expected = {
        "qwen4-dflash2-upstream": assets.CAPTURE[1],
        "dflash2-skip-anchor": "48f2ea3400c04ad1e4e988748457dddd9934416c1f12a5280fac56045bd9a68c",
    }
    for filename, digest in expected.items():
        patch = check_patches.PATCHES / (filename + ".patch")
        assert hashlib.sha256(patch.read_bytes()).hexdigest() == digest


def test_markdown_links():
    def assert_links(text, directory):
        for token in MarkdownIt("commonmark").enable("table").parse(text):
            for child in token.children or ():
                href = child.attrGet("href") or child.attrGet("src")
                if not href:
                    continue
                link = urlsplit(href)
                if link.scheme:
                    assert link.scheme == "https", href
                    continue
                target = (directory / unquote(link.path)).resolve()
                assert target.is_relative_to(REPO) and target.exists(), (directory, href)

    for md in [*REPO.glob("*.md"), *(REPO / "qwen4").rglob("*.md")]:
        assert_links(md.read_text(), md.parent)
    for cell in nbformat.read(make_notebook.NOTEBOOK, as_version=4).cells:
        if cell.cell_type == "markdown":
            assert_links(cell.source, make_notebook.ROOT)
