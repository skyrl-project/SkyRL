"""
uv run --isolated --extra dev pytest tests/test_sql_tool.py
"""

import os
import sqlite3

import pandas as pd
import pytest

from skyrl_gym.tools.sql import SQLCodeExecutorToolGroup

DB_ID = "shop"
# ids ascend while amounts descend, and each customer appears three times
ORDER_ROWS = [(order_id, f"customer_{order_id % 4}", 100 - order_id) for order_id in range(12)]


@pytest.fixture
def tool_group(tmp_path):
    db_dir = tmp_path / DB_ID
    db_dir.mkdir()
    conn = sqlite3.connect(os.path.join(db_dir, f"{DB_ID}.sqlite"))
    conn.execute("CREATE TABLE orders (id INTEGER, customer TEXT, amount INTEGER)")
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?)", ORDER_ROWS)
    conn.commit()
    conn.close()
    return SQLCodeExecutorToolGroup(db_file_path=str(tmp_path))


def _expected_observation(rows, turns_left):
    table = pd.DataFrame(rows).to_string(index=False)
    reminder = f"<reminder>You have {turns_left} turns left to complete the task.</reminder>"
    return f"\n\n<observation>{table}\n{reminder}</observation>\n\n"


def test_observation_keeps_query_order(tool_group):
    observation = tool_group.sql(DB_ID, "SELECT id FROM orders ORDER BY amount ASC", turns_left=3)

    rows_by_amount = [(order_id,) for order_id, _, _ in sorted(ORDER_ROWS, key=lambda row: row[2])]
    assert observation == _expected_observation(rows_by_amount, turns_left=3)


def test_observation_keeps_duplicate_rows(tool_group):
    observation = tool_group.sql(DB_ID, "SELECT customer FROM orders ORDER BY id", turns_left=2)

    customers = [(customer,) for _, customer, _ in ORDER_ROWS]
    assert observation == _expected_observation(customers, turns_left=2)


def test_observation_reports_sql_errors(tool_group):
    observation = tool_group.sql(DB_ID, "SELECT missing_column FROM orders", turns_left=1)

    assert "Error executing SQL: no such column: missing_column" in observation


def test_writes_are_rolled_back(tool_group):
    tool_group.sql(DB_ID, "DELETE FROM orders", turns_left=2)
    observation = tool_group.sql(DB_ID, "SELECT COUNT(*) FROM orders", turns_left=1)

    assert observation == _expected_observation([(len(ORDER_ROWS),)], turns_left=1)
