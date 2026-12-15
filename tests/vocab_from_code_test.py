import json
import subprocess
import sys
from pathlib import Path

import skill_uplift.vocab_from_code as vfc


def _run(source: Path) -> list[dict]:
    done = subprocess.run([sys.executable, vfc.__file__, str(source)], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def test_a_vocabulary_fixed_in_job_code_is_printed_as_data(tmp_path):
    (tmp_path / "train.py").write_text('PAD_TOKEN, UNK_TOKEN = "<pad>", "<unk>"\n')
    (tmp_path / "client.py").write_text(
        "import nvflare_not_installed.client as flare\n"
        "from train import PAD_TOKEN, UNK_TOKEN\n"
        "print('noise from the job')\n"
        "ALPHABET = 'CNO()='\n"
        "VOCAB = {PAD_TOKEN: 0, UNK_TOKEN: 1}\n"
        "VOCAB.update({c: i + 2 for i, c in enumerate(ALPHABET)})\n"
        "class Model(flare.Base):\n"
        "    pass\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit('never run as a script')\n")
    (tmp_path / "broken.py").write_text("raise RuntimeError('import fails')\nSHARED_VOCAB = {'x': 0}\n")
    assert _run(tmp_path) == [{"<pad>": 0, "<unk>": 1, "C": 2, "N": 3, "O": 4, "(": 5, ")": 6, "=": 7}]


def test_only_string_to_int_dicts_named_vocab_count(tmp_path):
    (tmp_path / "a.py").write_text("VOCAB = {'a': 'x'}\nOTHER = {'a': 0}\nshared_vocab = {'a': 0, 'b': 1}\n")
    assert _run(tmp_path) == [{"a": 0, "b": 1}]


def test_a_module_with_a_dataclass_still_yields_its_vocabulary(tmp_path):
    (tmp_path / "client.py").write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Args:\n"
        "    max_len: int = 160\n"
        "VOCAB = {'<pad>': 0, '<unk>': 1, 'C': 2}\n")
    assert _run(tmp_path) == [{"<pad>": 0, "<unk>": 1, "C": 2}]
