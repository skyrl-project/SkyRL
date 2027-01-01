"""Tests for filtering the SkyRL-SQL training split against SQLite databases."""

import sqlite3
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from examples.train.text_to_sql.filter_empty_gold import filter_training_data


@pytest.fixture
def db_path(tmp_path):
    for relative_path in ("spider/database", "SynSQL-2.5M/databases"):
        db_file = tmp_path / relative_path / "employees" / "employees.sqlite"
        db_file.parent.mkdir(parents=True)
        with closing(sqlite3.connect(db_file)) as conn, conn:
            conn.execute("CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT)")
            conn.execute("INSERT INTO employees VALUES (1, 'Jane')")
    return tmp_path


def _training_row(index, gold_sql, data="spider"):
    return {
        "db_id": "employees",
        "data": data,
        "reward_spec": {"method": "rule", "ground_truth": gold_sql},
        "prompt": [{"role": "user", "content": f"Question {index}"}],
        "extra_info": {"index": index, "split": "train"},
    }


def test_filter_training_data_preserves_scorable_rows(db_path, tmp_path, capsys):
    train_path = tmp_path / "train.parquet"
    output_path = tmp_path / "train_nonempty.parquet"
    rows = [
        _training_row(0, "SELECT name FROM employees"),
        _training_row(1, "SELECT name FROM employees WHERE id = 2", data="synsql"),
        _training_row(2, "SELECT name FROM missing_table"),
        _training_row(3, "SELECT COUNT(*) FROM employees WHERE id = 2", data="synsql"),
    ]
    pq.write_table(pa.Table.from_pylist(rows).replace_schema_metadata({b"split": b"train"}), train_path)

    filter_training_data(train_path, db_path, output_path)

    original = pq.read_table(train_path)
    assert original.to_pylist() == rows
    assert pq.read_table(output_path).equals(original.take([0, 3]), check_metadata=True)
    report = capsys.readouterr()
    assert "Kept 2/4 rows (empty results: 1, query failures: 1)." in report.out
    assert "Gold query failed for row 2 (spider/employees)." in report.err


def test_filter_training_data_rejects_an_empty_split(db_path, tmp_path):
    train_path = tmp_path / "train.parquet"
    output_path = tmp_path / "train_nonempty.parquet"
    rows = [_training_row(0, "SELECT name FROM employees WHERE id = 2")]
    pq.write_table(pa.Table.from_pylist(rows), train_path)

    with pytest.raises(ValueError, match="No training rows have a non-empty gold query result"):
        filter_training_data(train_path, db_path, output_path)

    assert not output_path.exists()


def test_filter_training_data_does_not_overwrite_input(db_path, tmp_path):
    train_path = tmp_path / "train.parquet"
    rows = [_training_row(0, "SELECT name FROM employees")]
    pq.write_table(pa.Table.from_pylist(rows), train_path)

    with pytest.raises(ValueError, match="output path must differ"):
        filter_training_data(train_path, db_path, train_path)

    assert pq.read_table(train_path).to_pylist() == rows


def test_filter_training_data_rejects_missing_database(tmp_path):
    train_path = tmp_path / "train.parquet"
    output_path = tmp_path / "train_nonempty.parquet"
    rows = [_training_row(0, "SELECT name FROM employees")]
    pq.write_table(pa.Table.from_pylist(rows), train_path)

    with pytest.raises(FileNotFoundError, match="Database file not found at"):
        filter_training_data(train_path, tmp_path, output_path)

    assert not output_path.exists()
