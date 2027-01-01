"""Keep the SkyRL-SQL training rows with a non-empty gold query result."""

import argparse
import sys
from pathlib import Path

import pyarrow.parquet as pq

from skyrl_gym.envs.sql.env import SQLEnv, Text2SQLEnvConfig
from skyrl_gym.envs.sql.utils import execute_sql_wrapper_single


def filter_training_data(train_path: Path, db_path: Path, output_path: Path) -> None:
    """Write the scorable rows to a new Parquet file and report exclusions."""
    if train_path.resolve() == output_path.resolve():
        raise ValueError("The output path must differ from the input training file.")

    table = pq.read_table(train_path)
    env_config = Text2SQLEnvConfig(db_path=str(db_path))
    kept_indices = []
    empty_count = 0
    failed_count = 0

    for index, row in enumerate(table.select(["db_id", "data", "reward_spec"]).to_pylist()):
        env = SQLEnv(env_config=env_config, extras=row)
        _, _, result, succeeded, _ = execute_sql_wrapper_single(env.db_file, env.gold_sql, timeout=30, output_str="")
        if not succeeded:
            failed_count += 1
            print(f"Gold query failed for row {index} ({row['data']}/{row['db_id']}).", file=sys.stderr)
        elif not result:
            empty_count += 1
        else:
            kept_indices.append(index)

    print(
        f"Kept {len(kept_indices)}/{table.num_rows} rows (empty results: {empty_count}, query failures: {failed_count})."
    )
    if not kept_indices:
        raise ValueError("No training rows have a non-empty gold query result.")

    pq.write_table(table.take(kept_indices), output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Path to the original train.parquet file.")
    parser.add_argument(
        "--db-path", type=Path, required=True, help="OmniSQL directory used by the text2sql environment."
    )
    parser.add_argument("--output", type=Path, required=True, help="Path to the filtered training Parquet file.")
    args = parser.parse_args()
    filter_training_data(args.train, args.db_path, args.output)


if __name__ == "__main__":
    main()
