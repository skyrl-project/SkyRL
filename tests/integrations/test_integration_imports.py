"""The integrations' public names import from their packages."""

import pytest


def test_harbor_exports():
    pytest.importorskip("harbor")
    from skyrl.integration import harbor
    from skyrl.integration.harbor import HarborGenerator, HarborTaskDataset

    assert HarborGenerator.__module__ == "skyrl.integration.harbor.harbor_generator"
    assert HarborTaskDataset.__module__ == "skyrl.integration.harbor.dataset"
    assert {"HarborGenerator", "HarborTaskDataset"} <= set(dir(harbor))
    with pytest.raises(AttributeError):
        harbor.NotAName


def test_harbor_skycap_exports():
    pytest.importorskip("harbor")
    pytest.importorskip("skycap")
    import skyrl.integration.harbor_skycap as harbor_skycap

    for name in harbor_skycap.__all__:
        assert getattr(harbor_skycap, name).__name__ == name


def test_record_index_imports_without_harbor():
    """`record_index pull` must run where Harbor isn't installed: import it in a fresh
    process that refuses any Harbor import."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'harbor' or name.startswith('harbor.'):\n"
        "            raise ImportError('harbor is blocked')\n"
        "sys.meta_path.insert(0, Block())\n"
        "import skyrl.integration.harbor_skycap as pkg\n"
        "from skyrl.integration.harbor_skycap.record_index import SkycapRecordIndex\n"
        "assert pkg.SkycapRecordIndex is SkycapRecordIndex\n"
        "assert not any(m == 'harbor' or m.startswith('harbor.') for m in sys.modules)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_configs_import_without_harbor_or_skycap():
    """The config modules import, and the trial config loads, in a fresh process that refuses any Harbor or
    skycap import."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('harbor', 'skycap'):\n"
        "            raise ImportError(f'{name} is blocked')\n"
        "sys.meta_path.insert(0, Block())\n"
        "from skyrl.integration.harbor import HarborSkyRLConfig, load_harbor_trial_config\n"
        "from skyrl.integration.harbor_skycap import HarborSkycapConfig\n"
        "from skyrl.integration.harbor_skycap.config import require_api_key\n"
        "cfg = HarborSkycapConfig.from_cli_overrides(['skycap.exposure.type=external_host'])\n"
        "assert isinstance(cfg, HarborSkyRLConfig) and require_api_key(cfg)\n"
        "assert load_harbor_trial_config({'agent': {'name': 'oracle'}})['agent']['name'] == 'oracle'\n"
        "assert not any(m.split('.')[0] in ('harbor', 'skycap') for m in sys.modules)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "entrypoint, blocked, extras",
    [
        ("main_harbor", "harbor", "the harbor extra"),
        ("main_harbor_generate", "harbor", "the harbor extra"),
        ("main_harbor_skycap", "skycap", "the harbor and skycap extras"),
    ],
)
def test_entrypoints_name_the_extras_they_miss(entrypoint, blocked, extras):
    """Importing a Harbor entrypoint where its extra isn't installed fails with the extra's name."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        f"        if name.split('.')[0] == {blocked!r}:\n"
        "            raise ModuleNotFoundError(f'No module named {name!r}', name=name)\n"
        "sys.meta_path.insert(0, Block())\n"
        f"import skyrl.train.entrypoints.{entrypoint}\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode != 0
    assert f"ModuleNotFoundError: {entrypoint} needs {extras}" in result.stderr


def test_all_matches_exports():
    import skyrl.integration.harbor as harbor
    import skyrl.integration.harbor_skycap as harbor_skycap

    for pkg in (harbor, harbor_skycap):
        assert sorted(pkg.__all__) == sorted(pkg._EXPORTS)
